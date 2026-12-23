#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <algorithm>
#include <vector>
#include <random>
#include <cstring>
#include <cstdint>
#include <omp.h>
using namespace std;
constexpr int W=1920,H=804,N=3072;
constexpr float tau=6.28318530718f;
struct V{
 float x,y,z;
 V operator+(V a) const{return {x+a.x,y+a.y,z+a.z};}
 V operator-(V a) const{return {x-a.x,y-a.y,z-a.z};}
 V operator*(float f)const{return {x*f,y*f,z*f};}
 V operator*(V a)const{return {x*a.x,y*a.y,z*a.z};}
 void operator+=(V a){x+=a.x;y+=a.y;z+=a.z;}
};
inline V mix(V a,V b,float s){return a+(b-a)*s;}
inline float sat(float a){return min(1.f,max(a,0.f));}
inline float sm(float a){a=sat(a);return a*a*(3-2*a);}
inline float sm(float a,float b,float x){return sm((x-a)/(b-a));}
inline float sq(float a){return a*a;}
inline float mix(float a,float b,float s){return a+(b-a)*s;}
float noiseTable[512*512];
inline float point(int x,int y){return noiseTable[(x&511)+512*(y&511)];}
inline float noise(float x,float y){
 int u=floorf(x),v=floorf(y);float a=sm(x-u),b=sm(y-v);
 return mix(mix(point(u,v),point(u+1,v),a),mix(point(u,v+1),point(u+1,v+1),a),b);
}
inline float field(float x,float y,int k=6,float gain=.59f){
 float z=0,m=1;for(int i=0;i<k;++i){
 z+=m*noise(x,y);m*=gain;float a=x*1.728f+y*1.282f;y=1.728f*y-x*1.282f;x=a;}return z;
}
mt19937 gen(76543);normal_distribution<float> gaussian;
inline float rnd(){return gen()/4294967296.f;}
inline float gaus(){return gaussian(gen);}
struct Tex{V c;float dust;};
Tex *mapgrid;
float strength(float x,float y){float r=sqrtf(x*x+y*y),ori=atan2f(y,x);
 float phi=2*ori+9.4f*logf(1+5*r)+.9f;
 return powf(.5f+.5f*cosf(phi),2.5f)+.28f*powf(.5f+.5f*cosf(2*phi+1.5f),2.f);
}
void bake(){
 for(auto &v:noiseTable)v=(rnd()-.5f)*2;
 mapgrid=new Tex[N*N];
 #pragma omp parallel for schedule(dynamic)
 for(int i=0;i<N;i++)for(int j=0;j<N;j++){
 float x=2.45f*(j-N*.5f)/N,y=2.45f*(i-N*.5f)/N;
 float radius=sqrtf(x*x+y*y);
 if(radius>1.16f){mapgrid[i*N+j]={{},0}; continue;}
 float a=field(x*8-5,y*8,5),b=field(x*8+3,y*8-11,6);
 float xx=x+.026f*a,yy=y+.026f*b;
 float f=field(xx*17,yy*17,6,.68f);
 float g=field(xx*11-10,yy*11+23,6,.67f);
 float h=field((xx+.01f*f)*42,(yy+.01f*g)*42,5,.65f);
 float k=field(xx*150,yy*150,4,.72f);
 float arms=strength(xx,yy),m=sm(1.13f,.64f,radius)*expf(-2.0f*radius);
 float lane=strength(xx-.08f*yy,yy+.08f*xx);
 float dust=sm(-.85f,.85f,f+.3f*h+.15f*k)*lane*sm(.02f,.25f,radius)*sm(1.15f,.67f,radius);
 float clouds=expf(.86f*g+.64f*h+.32f*k);
 float fil=expf(-fabsf(g+.2f*k)*7.f);
 V c=mix({.1,.42,.93},{.94,.37,.09},sm(-.7f,.6f,b-.35f*f));
 c=mix(c,{1,.63,.35},sm(.42f,.02f,radius));
 c=c*(m*(.031f+.26f*arms)*(.4f+clouds*.42f+fil*.56f));
 c+=V{.11,.34,.72}*(m*(.02f+.04f*g+.15f*arms)*sm(.18f,.61f,radius));
 c+=V{.98,.49,.25}*(expf(-radius*10.4f)*.54f+expf(-radius*29)*2.5f);
 c+=V{1,.26,.08}*(fil*.175f*sm(.04f,1.f,h)*arms*m);
 c=c*expf(-dust*4.7f);
 mapgrid[i*N+j]={c,dust};
 }}
inline Tex sample(float x,float y){
 float u=x*(N/2.45f)+N*.5f,v=y*(N/2.45f)+N*.5f;int a=int(u),b=int(v);
 if(unsigned(a)>=N-1||unsigned(b)>=N-1)return {{},0};
 Tex *p=mapgrid+b*N+a;float tx=u-a,ty=v-b;
 return {mix(mix(p->c,p[1].c,tx),mix(p[N].c,p[N+1].c,tx),ty),mix(mix(p->dust,p[1].dust,tx),mix(p[N].dust,p[N+1].dust,tx),ty)};
}
struct Star{float x,y,z;V col;float rad;};
vector<Star> stars,sky;
void makeStars(){
 for(int i=0;i<320000;i++){
 float r=.96f*sqrtf(rnd()),a=tau*rnd(),x=r*cosf(a),y=r*sinf(a);
 float p=strength(x,y)*.84f+.17f;
 if(rnd()>p*.91f+.10f)continue;
 float depth=.025f*gaus();
 V c=mix({.24,.54,1},{1,.67,.4},sm(0,1,rnd()+.32f-r*.76f));
 float light=.015f*powf(max(.00075f,rnd()),-.86f)*sm(.99f,.72f,r);
 stars.push_back({x,y,depth,c*(light*expf(-sample(x,y).dust*2.7f)),.44f+min(.98f,light*.18f)});
 }
 for(int i=0;i<480;i++){
 float r=.9f*sqrtf(rnd()),a=(tau*(i%2)-9.4f*logf(1+5*r)-.9f)*.5f+gaus()*.16f;
 float x=r*cosf(a),y=r*sinf(a),z=.018f*gaus(),spread=.0025f+.020f*rnd();
 V col=mix({.26,.62,1},{1,.53,.2},sq(rnd()));
 float p=.045f*sm(.97f,.72f,r)*expf(-sample(x,y).dust*2.4f);
 for(int j=0;j<175;j++)stars.push_back({x+spread*gaus(),y+spread*gaus(),z+spread*.32f*gaus(),col*(p*(.05f+sq(rnd()))),.6f});
 }
 for(int i=0;i<21000;i++){float b=.0017f*powf(max(.0002f,rnd()),-.93f);
 sky.push_back({rnd()*1.7f-.85f,rnd()-.5f,rnd(),mix({.47,.74,1},{1,.75,.58},rnd())*b,.48f+b*.07f});}
 }
V pic[H*W],pix[H*W],glow[H*W/4],tmp[H*W/4];
unsigned char out[H*W*3];
inline void dot(float x,float y,V c,float size){
 if(x<-10||y<-10||x>W+10||y>H+10)return;
 float w=.5f/(size*size);int d=int(size*2.8f+.85f);
 for(int j=max(0,(int)y-d);j<=min(H-1,(int)y+d);j++)for(int i=max(0,(int)x-d);i<=min(W-1,(int)x+d);i++){
 float s=w*(sq(i-x)+sq(j-y));
 if(s<5)pic[j*W+i]+=c*expf(-s);}
}
void blur(int sz,int step,int length,int extent,V* from,V* to){
 #pragma omp parallel for
 for(int r=0;r<extent;r++){int o=step==1?r*length:r;
 V c={};for(int i=-sz;i<=sz;i++)c+=from[o+step*max(0,i)];
 for(int i=0;i<length;i++){
 to[o+i*step]=c*(1.f/(2*sz+1));
 c+=from[o+step*min(length-1,i+sz+1)]-from[o+step*max(i-sz,0)];
 }}
}
void bloom(int size,float fac){
 for(int i=0;i<2;++i){blur(size,1,W/2,H/2,glow,tmp);blur(size,W/2,H/2,W/2,tmp,glow);}
 #pragma omp parallel for
 for(int j=0;j<H;j++)for(int i=0;i<W;i++)pic[j*W+i]+=glow[(j/2)*(W/2)+i/2]*fac;
}
inline float transfer(float a){a=max(0.f,a);return sqrtf((a*(2.51f*a+.03f))/(a*(2.43f*a+.59f)+.14f));}
void render(int f){
 float t=f/239.f,mid=sm(.02f,.77f,t),dist=.13f*expf(mid*2.46f+.22f*t);
 float az=-.37f+t*1.05f,el=.82f-.47f*mid+.04f*sin(t*5),ca=cosf(az),sa=sinf(az),se=sinf(el),ce=cosf(el);
 float cx=.405f*(1-mid),cy=.105f*(1-mid);
 float roll=.34f-.54f*sm(0,1,t),cr=cosf(roll),sr=sinf(roll),focal=.93f;
 float oy=.004f-.044f*sm(.32f,.92f,t),ox=-.028f*sm(.46f,.92f,t);
 #pragma omp parallel for schedule(static)
 for(int j=0;j<H;j++)for(int i=0;i<W;i++){
 float x=(i-W*.5f)/W-ox,y=(j-H*.5f)/W-oy;
 float u=(cr*x+sr*y)/focal,v=(-sr*x+cr*y)/focal,d=se+v*ce;
 float g=dist/max(d,.0001f),dx=u*se*g,dy=-v*g;
 float X=cx+ca*dx-sa*dy,Y=cy+sa*dx+ca*dy;
 Tex q=sample(X,Y);
 V c=q.c*(.97f+.58f*mid);
 c+=V{.003f,.006f,.012f}*(.96f+.38f*noise(x*5+.05*t,y*5));
 if(mid<1){float u=field(X*140,Y*140,4,.73f);
 c=c*(1+(1-mid)*.31f*u);}
 pic[j*W+i]=c;
 }
 for(auto s:sky){
 float x=s.x+.044f*t*s.z,y=s.y+.03f*t;
 dot((.5f+x*cr-y*sr)*W,.5f*H+(x*sr+y*cr)*W,s.col*(.26f+mid),s.rad);}
 for(auto &s:stars){
 float x=s.x-cx,y=s.y-cy,u=ca*x+sa*y,v=-sa*x+ca*y;
 float dz=dist+v*ce-s.z*se;
 if(dz<.035f)continue;
 float sc=focal*W/dz;v=-v*se-s.z*ce;
 float sx=(.5f+ox)*W+sc*(u*cr-v*sr),sy=H*.5f+oy*W+sc*(u*sr+v*cr);
 if(sx<0||sx>=W||sy<0||sy>=H)continue;
 float blur=.16f*abs(s.z)*16.f/dz;
 float rad=min(4.f,s.rad+.052f/dz+blur);
 dot(sx,sy,s.col*(min(11.f,.74f/(dz*dz)+.18f)*sm(.05f,.16f,dz)/(.35f+rad*rad)),rad);
 }
 for(int y=0;y<H/2;y++)for(int x=0;x<W/2;x++){
 V *h=pic+2*y*W+2*x;glow[y*W/2+x]=(h[0]+h[1]+h[W]+h[W+1])*.25f;}
 bloom(2,.35f);bloom(8,.32f);bloom(30,.21f);
 #pragma omp parallel for
 for(int j=0;j<H;j++)for(int i=0;i<W;i++){
 int id=j*W+i;float x=(i-W*.5f)/W,y=(j-H*.5f)/W;
 V c=pic[id];
 float v=1-1.42f*(x*x+y*y);
 c=c*(.87f*v);
 float n=1.4f*point(i+f*113,j+f*217);
 out[3*id]=clamp(transfer(c.x)*250+3+n,0.f,255.f);
 out[3*id+1]=clamp(transfer(c.y)*251+3+n,0.f,255.f);
 out[3*id+2]=clamp(transfer(c.z)*252+4+n,0.f,255.f);
 }}
int main(int argc,char**argv){
 omp_set_num_threads(2);bake();makeStars();fprintf(stderr,"%zu stars\n",stars.size());
 if(argc>1){for(int i=1;i<argc;i++){int f=atoi(argv[i]);render(f);char name[99];sprintf(name,"preview%03d.ppm",f);FILE *fp=fopen(name,"wb");fprintf(fp,"P6\n%d %d\n255\n",W,H);fwrite(out,1,sizeof(out),fp);fclose(fp);}return 0;}
 for(int f=0;f<240;f++){render(f);fwrite(out,1,sizeof(out),stdout);if(f%12==0)fprintf(stderr,"%d\n",f);}
}
