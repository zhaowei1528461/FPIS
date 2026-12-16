"""C2 natural cubic spline, validated against the selected lane centerlines."""
import bisect
import math
from .routing import raw_at
from .xodr import distance


class CubicSpline:
    def __init__(self, t, values):
        self.t,self.values = t,values
        n = len(t)
        self.second = [0.0]*n
        upper,rhs = [0.0]*n,[0.0]*n
        for i in range(1,n-1):
            left,right = t[i]-t[i-1],t[i+1]-t[i]
            diagonal = 2*(left+right)-left*upper[i-1]
            upper[i] = right/diagonal
            rhs[i] = (6*((values[i+1]-values[i])/right-(values[i]-values[i-1])/left)-left*rhs[i-1])/diagonal
        for i in range(n-2,0,-1):
            self.second[i] = rhs[i]-upper[i]*self.second[i+1]

    def evaluate(self,q):
        i = max(0,min(len(self.t)-2,bisect.bisect_right(self.t,q)-1))
        h = self.t[i+1]-self.t[i]
        a,b = (self.t[i+1]-q)/h,(q-self.t[i])/h
        m0,m1 = self.second[i],self.second[i+1]
        y0,y1 = self.values[i],self.values[i+1]
        value = a*y0+b*y1+((a**3-a)*m0+(b**3-b)*m1)*h*h/6
        first = (y1-y0)/h+h*((1-3*a*a)*m0+(3*b*b-1)*m1)/6
        second = a*m0+b*m1
        return value,first,second


def unique_stations(values):
    result = []
    for value in sorted(values):
        if not result or value-result[-1]>1e-7:
            result.append(value)
    return result


def regularize(t,values,anchors,weight):
    """Minimize tracking error + weight * integrated squared second derivative.

    Endpoints and ordered via points are hard constraints. Conjugate gradients
    solves the symmetric positive definite system without numpy/scipy.
    """
    if weight == 0:
        return values[:]
    fixed = {min(range(len(t)),key=lambda i:abs(t[i]-a)) for a in anchors}
    fixed.update((0,len(t)-1))
    rows = []
    for i in range(1,len(t)-1):
        h0,h1 = t[i]-t[i-1],t[i+1]-t[i]
        scale = math.sqrt(2/(h0+h1))
        rows.append((i-1,i,i+1,scale/h0,-scale*(1/h0+1/h1),scale/h1))
    def matrix(vector):
        result = vector[:]
        for i,j,k,a,b,c in rows:
            term = weight*(a*vector[i]+b*vector[j]+c*vector[k])
            result[i] += a*term
            result[j] += b*term
            result[k] += c*term
        return result
    fixed_vector = [v if i in fixed else 0.0 for i,v in enumerate(values)]
    offset = matrix(fixed_vector)
    rhs = [values[i]-offset[i] if i not in fixed else 0.0 for i in range(len(t))]
    def reduced(vector):
        result = matrix(vector)
        return [0.0 if i in fixed else v for i,v in enumerate(result)]
    solution = [v if i not in fixed else 0.0 for i,v in enumerate(values)]
    residual = [b-a for a,b in zip(reduced(solution),rhs)]
    direction = residual[:]
    square = sum(v*v for v in residual)
    threshold = max(1e-20,sum(v*v for v in rhs)*1e-22)
    for _ in range(max(50,len(t)*4)):
        if square <= threshold:
            break
        product = reduced(direction)
        denominator = sum(a*b for a,b in zip(direction,product))
        if denominator<=0:
            raise ValueError('Invalid smoothing system')
        alpha = square/denominator
        solution = [a+alpha*b for a,b in zip(solution,direction)]
        residual = [a-alpha*b for a,b in zip(residual,product)]
        next_square = sum(v*v for v in residual)
        direction = [a+(next_square/square)*b for a,b in zip(residual,direction)]
        square = next_square
    if square > max(threshold*100,1e-12):
        raise ValueError('Centerline smoothing did not converge')
    return [fixed_vector[i]+solution[i] for i in range(len(t))]


def smooth(route,spacing=0.5,control_spacing=2.0,max_deviation=0.35,
           vehicle_width=1.8,margin=0.2,max_curvature=None,smoothing_weight=100.0):
    for name,value in [('spacing',spacing),('control_spacing',control_spacing),
                       ('max_deviation',max_deviation),('vehicle_width',vehicle_width)]:
        if not math.isfinite(value) or value<=0:
            raise ValueError('%s must be finite and positive' % name)
    if not math.isfinite(margin) or margin<0:
        raise ValueError('margin must be finite and nonnegative')
    if not math.isfinite(smoothing_weight) or smoothing_weight<0:
        raise ValueError('smoothing_weight must be finite and nonnegative')
    if max_curvature is not None and (not math.isfinite(max_curvature) or max_curvature<=0):
        raise ValueError('max_curvature must be finite and positive')
    end = route['stations'][-1]
    failure = ''
    attempts = [(control_spacing,smoothing_weight/(4**i)) for i in range(5)]
    attempts += [(control_spacing/(2**i),0.0) for i in range(6)]
    for step,weight in attempts:
        controls = unique_stations([i*step for i in range(int(end/step)+1)]+
                                   [end]+route['anchor_stations'])
        source = [raw_at(route,t)[0] for t in controls]
        sx = CubicSpline(controls,regularize(controls,[p[0] for p in source],route['anchor_stations'],weight))
        sy = CubicSpline(controls,regularize(controls,[p[1] for p in source],route['anchor_stations'],weight))
        # Check at <= 0.1 m in reference arc length, including every spline knot.
        delta = min(0.1,spacing/4,step/4)
        samples = unique_stations([i*delta for i in range(int(end/delta)+1)]+
                                  controls+route['anchor_stations']+[end])
        positions,arc = [],[0.0]
        largest_deviation,largest_kappa = 0.0,0.0
        valid = True
        for t in samples:
            x,dx,ddx = sx.evaluate(t)
            y,dy,ddy = sy.evaluate(t)
            raw,key,index = raw_at(route,t)
            speed2 = dx*dx+dy*dy
            if speed2<1e-10:
                valid,failure = False,'Spline has a stationary tangent'
                break
            # Exported piecewise reference lines can contain centimetre-scale
            # backward spikes after applying the lane-normal offset. Use the
            # local road direction over 1 m, rather than requiring the smooth
            # path to follow each of these digitization artefacts backwards.
            a = raw_at(route,max(0.0,t-0.5))[0]
            b = raw_at(route,min(end,t+0.5))[0]
            if dx*(b[0]-a[0])+dy*(b[1]-a[1]) < -1e-6:
                valid,failure = False,'Spline reverses the direction of travel'
                break
            deviation = distance((x,y),raw)
            allowed = min(max_deviation,raw[4]/2-vehicle_width/2-margin)
            curvature = (dx*ddy-dy*ddx)/speed2**1.5
            largest_deviation = max(largest_deviation,deviation)
            largest_kappa = max(largest_kappa,abs(curvature))
            if deviation > allowed+1e-8:
                valid,failure = False,'Spline exceeds the lane corridor or max_deviation'
                break
            if max_curvature is not None and abs(curvature)>max_curvature:
                valid,failure = False,'Spline exceeds max_curvature'
                break
            if positions:
                arc.append(arc[-1]+distance(positions[-1],(x,y)))
            positions.append((x,y))
        if not valid:
            continue
        anchor_arcs = []
        for t in route['anchor_stations']:
            i = min(len(samples)-1,bisect.bisect_left(samples,t))
            anchor_arcs.append(arc[i])
        queries = unique_stations([i*spacing for i in range(int(arc[-1]/spacing)+1)]+
                                  [arc[-1]]+anchor_arcs)
        result = []
        previous_yaw = None
        for query in queries:
            i = max(0,min(len(arc)-2,bisect.bisect_right(arc,query)-1))
            ratio = (query-arc[i])/(arc[i+1]-arc[i])
            t = samples[i]+ratio*(samples[i+1]-samples[i])
            x,dx,ddx = sx.evaluate(t)
            y,dy,ddy = sy.evaluate(t)
            raw,key,_ = raw_at(route,t)
            speed2 = dx*dx+dy*dy
            if speed2<1e-10:
                valid,failure = False,'Exported spline point has a stationary tangent'
                break
            deviation = distance((x,y),raw)
            allowed = min(max_deviation,raw[4]/2-vehicle_width/2-margin)
            curvature = (dx*ddy-dy*ddx)/speed2**1.5
            a = raw_at(route,max(0.0,t-0.5))[0]
            b = raw_at(route,min(end,t+0.5))[0]
            if deviation>allowed+1e-8 or dx*(b[0]-a[0])+dy*(b[1]-a[1]) < -1e-6:
                valid,failure = False,'Exported spline point violates corridor or direction'
                break
            if max_curvature is not None and abs(curvature)>max_curvature:
                valid,failure = False,'Exported spline point exceeds max_curvature'
                break
            largest_deviation = max(largest_deviation,deviation)
            largest_kappa = max(largest_kappa,abs(curvature))
            yaw = math.atan2(dy,dx)
            if previous_yaw is not None:
                yaw = previous_yaw+math.atan2(math.sin(yaw-previous_yaw),math.cos(yaw-previous_yaw))
            previous_yaw = yaw
            station = result[-1]['s']+distance((result[-1]['x'],result[-1]['y']),(x,y)) if result else 0.0
            result.append(dict(x=x,y=y,z=raw[2],yaw=yaw,
                kappa=curvature,s=station,
                lane_key=key,road_s=raw[3],lane_width=raw[4]))
        if not valid:
            continue
        anchor_indices = [min(range(len(queries)),key=lambda i:abs(queries[i]-a)) for a in anchor_arcs]
        return result,dict(method='regularized_natural_cubic_spline_C2',control_spacing_m=step,
            smoothing_weight=weight,
            validation_spacing_m=delta,max_centerline_deviation_m=largest_deviation,
            max_abs_curvature_per_m=largest_kappa,max_allowed_deviation_m=max_deviation,
            vehicle_width_m=vehicle_width,margin_m=margin,
            max_curvature_limit_per_m=max_curvature,anchor_point_indices=anchor_indices,
            anchor_path_s_m=[result[i]['s'] for i in anchor_indices])
    raise ValueError('Cannot produce a valid smooth route: '+failure)
