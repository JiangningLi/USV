// Offline CPU kernel. Arrays are contiguous binary64, hull count is dynamic.
// This independent implementation is checked against the Python/torch equations.
#include <algorithm>
#include <array>
#include <cmath>
#include <limits>

namespace {
using std::abs;
using std::min;
using std::max;
using Vec = std::array<double, 8>;
constexpr double pi = 3.14159265358979323846;
struct Point {
    double x, y;
    Point operator-(Point q) const { return {x-q.x, y-q.y}; }
    double dot(Point q) const { return x*q.x + y*q.y; }
    double cross(Point q) const { return x*q.y - y*q.x; }
};
Point xy(const double* x) { return {x[0], x[1]}; }
double d2(Point p, Point a, Point b) {
    const Point d = b-a, r = p-a;
    const double s = std::clamp(r.dot(d)/max(1e-30,d.dot(d)),0.,1.);
    const double x=r.x-d.x*s, y=r.y-d.y*s;
    return x*x + y*y;
}
double seg2(Point a, Point b, Point c, Point d) {
    const Point u=b-a, v=d-c, w=c-a;
    const double det=u.cross(v);
    if (det != 0.) {
        const double s=w.cross(v)/det, t=w.cross(u)/det;
        if (s>=0 && s<=1 && t>=0 && t<=1) return 0.;
    }
    return min(min(d2(a,c,d),d2(b,c,d)),min(d2(c,a,b),d2(d,a,b)));
}
struct Field {
    // current east/north, north acceleration, north wind, and wave slopes.
    double ce=0, cn=0, an=0, wn=0, ke[3]{}, kn[3]{}, amp[3]{}, phase[3]{};
    bool active;
    Field(double t, const double* env):active(env[4]!=0.) {
        if (!active) return;
        const double phi=env[3];
        ce=.003;
        cn=env[0]*(1.+.10*std::sin(.18*t+phi));
        an=.018*env[0]*std::cos(.18*t+phi);
        wn=env[1]*(1.+.22*std::sin(.63*t+phi));
        constexpr double scale[]={1.,.62,.39}, angle[]={0.,.42,-.55}, weight[]={.32,.13,.08};
        for(int j=0;j<3;++j) {
            const double k=2*pi/(7.5*scale[j]);
            ke[j]=k*std::cos(phi+angle[j]);
            kn[j]=k*std::sin(phi+angle[j]);
            amp[j]=env[2]*weight[j];
            phase[j]=-t*std::sqrt(9.81*k);
        }
    }
};
struct Stage { Vec f; double power; };
Stage rhs(const double* a, const double* cmd, const double* h, const Field& e, double c0) {
    const double c=std::cos(a[2]),s=std::sin(a[2]),u=a[3],v=a[4],r=a[5];
    const double ve=c*u-s*v, vn=s*u+c*v;
    const double cx=c*e.ce+s*e.cn, cy=c*e.cn-s*e.ce;
    const double ur=u-cx, vr=v-cy;
    double fx=0,fy=0,fr=0;
    if (e.active) {
        const double dx=.25-ve, dy=e.wn-vn, norm=std::sqrt(dx*dx+dy*dy);
        const double wx=(c*dx+s*dy)*norm, wy=(c*dy-s*dx)*norm;
        double ze=0,zn=0;
        for(int j=0;j<3;++j) {
            double z=e.amp[j]*std::cos(e.ke[j]*a[0]+e.kn[j]*a[1]+e.phase[j]);
            ze+=e.ke[j]*z;
            zn+=e.kn[j]*z;
        }
        const double zx=c*ze+s*zn,zy=c*zn-s*ze;
        fx=.06*wx-6*zx;
        fy=.14*wy-9*zy;
        fr=.025*wy+1.1*zx*zy;
    }
    const double m0=6*h[0], m1=7.2*h[0], m2=12*h[0], iz=.88*h[0], lag=.095*h[2];
    const double fl=.5*(a[6]-a[7]/.14), fR=.5*(a[6]+a[7]/.14);
    return {{
        ve,vn,r,
        r*cy+((m1-m0)*s*e.an+m2*vr*r-h[1]*(4.2+6.8*abs(ur))*ur+a[6]+fx)/m1,
        -r*cx+((m2-m0)*c*e.an-m1*ur*r-h[1]*(14+24*abs(vr))*vr+fy)/m2,
        ((m1-m2)*ur*vr-h[1]*(1.65+2.2*abs(r))*r+a[7]+fr)/iz,
        (cmd[0]-a[6])/lag,(cmd[1]-a[7])/lag
    }, abs(fl*ur)+abs(fR*ur)+c0*(fl*fl+fR*fR)};
}
double step(const double* x, const double* cmd, const double* h, const Field& start,
            const Field& half, const Field& end, double dt, double* y, double c0) {
    Vec p;
    auto shift=[&](const Vec& k,double v) {
        for(int j=0;j<8;++j) p[j]=x[j]+v*k[j];
        return p.data();
    };
    const Stage a=rhs(x,cmd,h,start,c0);
    const Stage b=rhs(shift(a.f,.5*dt),cmd,h,half,c0);
    const Stage c=rhs(shift(b.f,.5*dt),cmd,h,half,c0);
    const Stage d=rhs(shift(c.f,dt),cmd,h,end,c0);
    for(int j=0;j<8;++j)
        y[j]=x[j]+(dt/6)*(a.f[j]+2*b.f[j]+2*c.f[j]+d.f[j]);
    return dt*(a.power+2*b.power+2*c.power+d.power)/6;
}

// Row layout [4 gaps, 4 first indices, 4 second indices, energy increment].
// Categories peer, moving/anchored contact, outer boundary, static polygon.
bool sweep(int n,int m,int b,const double* x,const double* y,const double* ob,
           const double* oe,const double* radii,const double* tr,const double* edges,double* out) {
    std::fill_n(out,4,std::numeric_limits<double>::infinity());
    std::fill_n(out+4,8,-1.);
    auto update=[&](int k,int i,int j,double gap) {
        if (gap<out[k]) {out[k]=gap;out[4+k]=i;out[8+k]=j;}
    };
    const Point zero{0,0};
    for(int i=0;i<n;++i) {
        const Point a=xy(x+8*i), z=xy(y+8*i);
        for(int j=i+1;j<n;++j)
            update(0,i,j,std::sqrt(d2(zero,a-xy(x+8*j),z-xy(y+8*j)))-radii[i]-radii[j]);
        for(int j=0;j<m;++j)
            update(1,i,j,std::sqrt(d2(zero,a-xy(ob+2*j),z-xy(oe+2*j)))-radii[i]-tr[j]);
        for(int j=0;j<b;++j) {
            const double* e=edges+6*j;
            const int k=e[4]==0.?2:3;
            // Bounding boxes can only prune edges that cannot change this gap.
            const double cap=out[k]+radii[i];
            if (max(a.x,z.x)+cap<min(e[0],e[2]) || min(a.x,z.x)-cap>max(e[0],e[2])
             || max(a.y,z.y)+cap<min(e[1],e[3]) || min(a.y,z.y)-cap>max(e[1],e[3])) continue;
            update(k,i,static_cast<int>(e[5]),std::sqrt(seg2(a,z,xy(e),xy(e+2)))-radii[i]);
        }
    }
    return *std::min_element(out,out+4)<=0.;
}
} // namespace

extern "C" int stf_advance(int n,int m,int b,int steps,double t0,double dt,double c0,
        double* x,const double* cmd,const double* hydro,const double* env,
        const double* traffic,const double* radii,const double* tr,const double* edges,double* rows) {
    // The caller checks dimensions. Each row consumes one synchronous substep.
    if (steps==0) return sweep(n,m,b,x,x,traffic,traffic,radii,tr,edges,rows) ? 1 : 0;
    for(int k=0;k<steps;++k) {
        const double t=t0+k*dt;
        const Field a(t,env), h(t+.5*dt,env), e(t+dt,env);
        double* y=x+8*n;
        double energy=0.;
        for(int i=0;i<n;++i)
            energy+=step(x+8*i,cmd+2*i,hydro+3*i,a,h,e,dt,y+8*i,c0);
        if (!std::isfinite(energy)) return -1;
        rows[12]=energy;
        if (sweep(n,m,b,x,y,traffic,traffic+2*m,radii,tr,edges,rows)) return k+1;
        x=y;
        rows+=13;
        traffic+=2*m;
    }
    return 0;
}


// Layout admission only. This offline manoeuvre is not a planner, cannot be
// requested by a planner and is never scored. It checks that the entire fleet
// can physically bypass the objects, using the same hard allocation and RK4.
namespace {
double inverse_drive(double f) {
    if (abs(f)<1e-6) return 0.;
    return std::copysign((25.+375.*min(1.,abs(f)/(f>=0?26.:16.)))/400.,f);
}
double motor(double q) {
    const double counts=std::nearbyint(400*std::clamp(q,-1.,1.));
    return max(0.,(abs(counts)-25)/375.) * (counts>=0?26.:-16.);
}
}
extern "C" int stf_bypass(int n,int m,int b,int nt,double* x,const double* hydro,
        const double* env,const double* traffic,const double* radii,const double* tr,
        const double* edges,double* rows,const double* path,double* common,double* cmd) {
    // path [nt,N,4] position and velocity at 50 Hz. Ideal local kinematics.
    for(int k=0;k<nt;++k) {
        for(int i=0;i<n;++i) {
            const double *z=x+8*i, *p=path+4*i;
            const double vx=p[2]+.82*(p[0]-z[0]),vy=p[3]+.82*(p[1]-z[1]);
            const double err=std::atan2(vy,vx)-z[2], u=z[3], v=z[4], r=z[5];
            const double mag=std::hypot(vx,vy);
            const bool idle=mag<.055;
            const double ud=idle?0.:min(1.15,mag)*max(.28,std::cos(err));
            const double rd=idle?0.:std::clamp(3.3*std::sin(err-.65*std::atan2(v,max(.22,u))),-.7,.7);
            const double fu=7.2*std::clamp(3.6*(ud-u),-.53,.46)-12*v*r+(4.2+6.8*abs(u))*u;
            const double nr=.88*4.8*(rd-r)+4.8*u*v+(1.65+2.2*abs(r))*r;
            const double left=inverse_drive(.5*(fu-nr/.14)),right=inverse_drive(.5*(fu+nr/.14));
            const double q=std::clamp(.5*(left+right),-.75,.75), steer=.5*(right-left);
            common[i]+=std::clamp(q-common[i],-.012,.012);
            const double fl=motor(common[i]-steer),fr=motor(common[i]+steer);
            cmd[2*i]=fl+fr;
            cmd[2*i+1]=.14*(fr-fl);
        }
        int rc=stf_advance(n,m,b,4,k*.02,.005,.015,x,cmd,hydro,env,traffic,radii,tr,edges,rows);
        if (rc) return rc<0?-1:4*k+rc;
        path+=4*n;
        x+=32*n;
        rows+=52;
        traffic+=8*m;
    }
    return 0;
}

