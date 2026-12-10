"""Create a metric map overview of the adjusted, frozen benchmark layouts."""
import argparse,json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import upgrade_connectivity as uc

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--out',type=Path,required=True);ap.add_argument('--objects',type=Path,required=True);a=ap.parse_args();uc.R=.03
    fig,axes=plt.subplots(5,2,figsize=(15,20));fig.suptitle('GRScenes multi-object 1.20x: adjusted layouts and task paths',fontsize=18,y=.995)
    for ax,ep in zip(axes.flat,sorted(a.out.glob('S*/episodes.json'))):
        d=json.loads(ep.read_text());g=np.load(ep.parent/'evaluation_grid.npz');origin=g['origin'];r=float(g['resolution']);h,w=g['floor'].shape
        rgb=np.full((h,w,3),.94);rgb[g['floor']]=[1.,1.,1.];rgb[g['blocked']&g['floor']]=[.32,.36,.39]
        for o in d['objects']:
            kernel=uc.asset_kernels(a.objects/(o['asset_id']+'.npz'),o['yaw_deg'])['full']
            rgb[uc.stamp((h,w),kernel,o['parking_cell'])]=[.1,.5,.9]
            rgb[uc.stamp((h,w),kernel,o['cell'])]=[.9,.15,.15]
        ax.imshow(rgb,origin='lower',extent=[origin[0],origin[0]+w*r,origin[1],origin[1]+h*r])
        for t in d['tasks']:
            route=np.asarray(t['reference_route_xy_m']);required=t['class']=='interaction_required'
            ax.plot(route[:,0],route[:,1],color='#3273b8' if required else '#e09a20',lw=.65,alpha=.40)
            ax.scatter(*t['start_position_m'][:2],c='#198448',marker='^',s=14,zorder=4)
            ax.scatter(*t['goal_position_m'][:2],c='#963e91',marker='x',s=14,zorder=4)
        for o in d['objects']:ax.annotate(o['instance_id'],o['position_m'][:2],xytext=(3,3),textcoords='offset points',fontsize=7,color='#a61919')
        lengths=[t['cleared_route_length_m'] for t in d['tasks']]
        ax.set_title(f"{d['id']} | 8 required + 2 controls | routes {min(lengths):.2f}-{max(lengths):.2f} m",fontsize=10)
        ax.set_aspect('equal');ax.tick_params(labelsize=7);ax.set_xlabel('x (m)',fontsize=8);ax.set_ylabel('y (m)',fontsize=8)
    legend=[Line2D([],[],color=c,marker=m,ls='None',label=l) for c,m,l in [('#e62626','s','Initial object'),('#1980e6','s','Parked object'),('#198448','^','Start'),('#963e91','x','Goal')]]
    legend += [Line2D([],[],color=c,label=l) for c,l in [('#3273b8','Required: all-parked reference'),('#e09a20','Control: initial reference')]]
    fig.legend(handles=legend,loc='lower center',ncol=3,fontsize=10);fig.tight_layout(rect=[0,.04,1,.98]);fig.savefig(a.out/'layout_overview.png',dpi=150);plt.close(fig)

if __name__=='__main__':main()
