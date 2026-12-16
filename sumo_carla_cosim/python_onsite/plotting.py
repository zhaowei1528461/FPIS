"""Optional diagnostic figure for offline/physical traces."""
def plot_episode(route,report,filename,dt=.1):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    figure=plt.figure(figsize=(12,7))
    grid=figure.add_gridspec(2,2,width_ratios=[1.2,1])
    spatial=figure.add_subplot(grid[:,0])
    lateral=figure.add_subplot(grid[0,1])
    speed=figure.add_subplot(grid[1,1])
    trace=report['trace']
    spatial.plot([p['x'] for p in route['points']],[p['y'] for p in route['points']],color='#adb5bd',linewidth=3,label='Global reference')
    spatial.plot([p['x'] for p in trace],[p['y'] for p in trace],color='#087e8b',linewidth=1.5,label='Python Onsite replay')
    spatial.set_aspect('equal',adjustable='box')
    spatial.set(xlabel='Map X [m]',ylabel='Map Y [m]',title=report['mode'])
    spatial.legend(fontsize=8)
    lateral.plot([p['station'] for p in trace],[p['lateral'] for p in trace],color='#087e8b')
    lateral.set(xlabel='Station [m]',ylabel='Lateral error [m]',title='Reference tracking error')
    times=[i*dt for i in range(len(trace))]
    speed.plot(times,[p['speed'] for p in trace],label='Actual',color='#087e8b')
    speed.plot(times,[p['target_speed'] for p in trace],label='Target',color='#e76f51',alpha=.7)
    speed.set(xlabel='Simulation time [s]',ylabel='Speed [m/s]',title='Longitudinal control')
    speed.legend(fontsize=8)
    for axis in (spatial,lateral,speed):
        axis.grid(alpha=.2)
    figure.tight_layout()
    figure.savefig(str(filename),dpi=150)
    plt.close(figure)
