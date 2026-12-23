"""Integration test using real H.264 and AAC, entirely offline."""
import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from render.trailer import assemble, probe, run
from render.check_output import collect


class TrailerTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.clip = self.root / 'one.mp4'
        self.out = self.root / 'result.mp4'
        run('-f', 'lavfi', '-i', 'testsrc2=size=480x270:rate=30:duration=1',
            '-c:v', 'libx264', self.clip)
        self.plan = dict(total_frames=24, shots=[
            dict(id='a', file='one.mp4', frames=12, in_frame=12),
            dict(id='b', file='one.mp4', frames=12)])

    def test_mix(self):
        run('-f', 'lavfi', '-i', 'sine=duration=1', self.root/'mix.wav')
        (self.root/'de.srt').write_text('1\n00:00:00,100 --> 00:00:00,900\nText\n')
        self.plan.update(audio='mix.wav', subtitles={'deu':'de.srt'})
        assemble(self.plan, self.root, self.out)
        self.assertEqual([s['codec_name'] for s in probe(self.out)], ['h264','aac','mov_text'])
        with self.assertRaises(ValueError):
            assemble(self.plan, self.root, self.out)

    def test_short(self):
        self.plan['shots'][0]['in_frame'] = 18
        with self.assertRaises(ValueError):
            assemble(self.plan, self.root, self.out)
        self.assertFalse(self.out.exists())

    def test_dry(self):
        (self.root/'one_meta.json').write_text('{"dry_run":true}')
        with self.assertRaisesRegex(ValueError, 'Dry run'):
            assemble(self.plan, self.root, self.out)

    def test_kaggle(self):
        meta = dict(id='one', dry_run=False, output_sha256=hashlib.sha256(self.clip.read_bytes()).hexdigest())
        (self.root/'one_meta.json').write_text(json.dumps(meta))
        target = self.root/'download'
        collect(self.root, 'one', target)
        self.assertEqual((target/'one.mp4').read_bytes(), self.clip.read_bytes())
        (target/'one.mp4').write_bytes(self.clip.read_bytes()[:128])
        with self.assertRaisesRegex(ValueError, 'hash'):
            collect(target, 'one', self.root)

    def test_preset(self):
        plan = json.loads((ROOT/'render/trailer.json').read_text())
        self.assertEqual(len(plan['shots']), 16)
        self.assertEqual(sum(s['frames'] for s in plan['shots']), 2160)


if __name__ == '__main__':
    unittest.main()
