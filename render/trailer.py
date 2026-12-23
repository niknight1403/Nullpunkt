"""Frame-accurate offline edit. All source paths are relative to the media folder."""
import argparse
import json
import subprocess as sp
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FPS = 24


def probe(path):
    data = sp.check_output(['ffprobe', '-v', 'error', '-show_streams', '-of', 'json', path])
    return json.loads(data)['streams']


def run(*args):
    sp.run(['ffmpeg', '-nostdin', '-v', 'error', '-xerror', *args], check=True)


def check_video(path, count):
    video = next(t for t in probe(path) if t['codec_type'] == 'video')
    if (video['codec_name'], video['width'], video['height'], video['avg_frame_rate'],
            int(video['nb_frames'])) != ('h264', 1920, 804, '24/1', count):
        raise ValueError(f'{path.name}: expected {count} frames at 1920x804 / 24 fps')


def assemble(plan, media, dest):
    media = media.resolve()
    dest = dest.resolve()
    if dest.exists() or dest.suffix.lower() != '.mp4':
        raise ValueError('Choose a new .mp4 output path')
    dest.parent.mkdir(parents=True, exist_ok=True)

    def source(name):
        p = (media / name).resolve()
        if not p.is_relative_to(media) or not p.is_file():
            raise ValueError(f'Missing local input: {name}')
        return p

    shots = plan['shots']
    total = sum(s['frames'] for s in shots)
    if not shots or total != plan['total_frames']:
        raise ValueError('Invalid timeline length')
    audio = source(plan['audio']) if plan.get('audio') else None
    subs = [(lang, source(path)) for lang, path in plan.get('subtitles', {}).items()]
    inputs = []
    for shot in shots:
        p = source(shot['file'])
        meta = p.with_name(p.stem + '_meta.json')
        if meta.exists() and json.loads(meta.read_text()).get('dry_run'):
            raise ValueError(f'Dry run rejected: {p.name}')
        inputs.append(p)
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        tmp = Path(tmp)
        lines = []
        for i, (shot, p) in enumerate(zip(shots, inputs)):
            count, start = shot['frames'], shot.get('in_frame', 0)
            if type(count) is not int or count < 1 or type(start) is not int or start < 0:
                raise ValueError('Invalid frame range')
            print(f"{shot['id']}  {p.name}  {count} frames", flush=True)
            out = tmp / f'{i:04}.mp4'
            vf = ('setpts=PTS-STARTPTS,fps=24,trim=start_frame=' + str(start)
                  + ':end_frame=' + str(start+count) + ',setpts=N/(24*TB),'
                  'scale=1920:804:force_original_aspect_ratio=increase:flags=lanczos,'
                  'crop=1920:804,setsar=1,format=yuv420p')
            run('-i', p, '-map', '0:v:0', '-vf', vf, '-r', '24', '-bf', '0', '-an', '-c:v', 'libx264',
                '-preset', 'veryfast', '-crf', '16', '-threads', '4', out)
            check_video(out, count)
            lines.append(f"file '{out.name}'\n")
        listing = tmp / 'list.txt'
        listing.write_text(''.join(lines))
        args = ['-f', 'concat', '-safe', '1', '-i', listing]
        maps = ['-map', '0:v:0', '-c:v', 'copy']
        if audio:
            args.extend(['-i', audio])
            maps.extend(['-map', '1:a:0', '-af', f'aresample=48000,atrim=end_sample={total*2000},asetpts=N/SR/TB',
                         '-c:a', 'aac', '-b:a', '256k', '-ac', '2', '-metadata:s:a:0', 'language=deu'])
        for i, (lang, path) in enumerate(subs):
            args.extend(['-i', path])
            maps.extend(['-map', f'{1+int(bool(audio))+i}:s:0', f'-metadata:s:s:{i}',
                         f'language={lang}', f'-disposition:s:{i}', '0'])
        result = tmp / 'master.mp4'
        run(*args, *maps, '-c:s', 'mov_text', '-movflags', '+faststart', result)
        check_video(result, total)
        streams = probe(result)
        for t in streams:
            if t['codec_type'] == 'audio' and abs(float(t['duration'])-total/FPS) > .001:
                raise ValueError('Audio length does not match timeline')
            if t['codec_type'] == 'subtitle' and float(t['duration']) > total/FPS+.001:
                raise ValueError('Subtitle exceeds timeline')
        run('-i', result, '-map', '0:v', '-map', '0:a?', '-f', 'null', '-')
        result.rename(dest)
        print(f'{dest}: {total} frames, {total/FPS:.3f} s')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', type=Path, default=ROOT/'render/trailer.json')
    parser.add_argument('--media', type=Path, default=ROOT/'media')
    parser.add_argument('--output', type=Path, default=ROOT/'outputs/NULLPUNKT.mp4')
    args = parser.parse_args()
    assemble(json.loads(args.plan.read_text(encoding='utf-8')), args.media, args.output)


if __name__ == '__main__':
    try:
        main()
    except (OSError, ValueError, KeyError, sp.CalledProcessError, StopIteration) as error:
        raise SystemExit(f'Render failed: {error}')
