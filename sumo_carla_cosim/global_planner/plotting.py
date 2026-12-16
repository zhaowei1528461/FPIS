"""Optional plot export; matplotlib is not a planner runtime dependency."""
def plot_route(map_data,route,filename):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    figure,axes = plt.subplots(1,2,figsize=(13,6),gridspec_kw={'width_ratios':[1.4,1]})
    for lane in map_data.lanes.values():
        axes[0].plot([p[0] for p in lane.samples],[p[1] for p in lane.samples],color='#ced4da',linewidth=1)
    points = route['points']
    axes[0].plot([p['x'] for p in points],[p['y'] for p in points],color='#087e8b',linewidth=2,label='A* + smooth centerline')
    for index,anchor in enumerate(route['anchors']):
        axes[0].scatter(anchor['x'],anchor['y'],color='#e76f51',s=35,zorder=5)
        axes[0].annotate('Start' if index==0 else 'Goal' if index==len(route['anchors'])-1 else 'Via %d'%index,
                         (anchor['x'],anchor['y']),xytext=(6,6),textcoords='offset points')
    axes[0].set_aspect('equal',adjustable='box')
    axes[0].set(xlabel='Map X [m]',ylabel='Map Y [m]',title='XODR topology global route')
    axes[0].legend(loc='best',fontsize=8)
    axes[1].plot([p['s'] for p in points],[p['kappa'] for p in points],color='#087e8b')
    axes[1].set(xlabel='Path station [m]',ylabel='Curvature [1/m]',title='Continuous spline curvature')
    for axis in axes:
        axis.grid(alpha=0.2)
    figure.tight_layout()
    figure.savefig(str(filename),dpi=160)
    plt.close(figure)
