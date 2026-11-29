"""Conservative backward reachable rectangles for the native TwoRoom action box."""

import numpy as np

from tworoom_certificate import PlantBound, position
import pusht_data_bridge as bridge


EPS = .002
LIMIT = 192


def intersect(rectangles, constraint):
    low = np.maximum(rectangles[:,:2],constraint[:2])
    high = np.minimum(rectangles[:,2:],constraint[2:])
    valid = (low<=high).all(-1)
    return np.column_stack((low[valid],high[valid]))


def compact(rectangles, outer):
    rows = np.unique(rectangles,axis=0)
    if not len(rows):
        return rows,False
    size = np.prod(rows[:,2:]-rows[:,:2],axis=1)
    order = np.argsort(-size,kind="stable")
    accepted = []
    for i in order:
        box = rows[i]
        if accepted:
            stack = rows[accepted]
            if ((stack[:,:2]<=box[:2]).all(-1)&(stack[:,2:]>=box[2:]).all(-1)).any():
                continue
        accepted.append(i)
        if len(accepted)>LIMIT:
            if outer:
                return np.r_[rows[:,:2].min(0),rows[:,2:].max(0)][None],True
            return rows[accepted[:LIMIT]],True
    return rows[accepted],False


class RoomReachability:
    def __init__(self,env,goal,deadline):
        bound = PlantBound.from_env(env)
        self.normal = bound.normal
        self.center = bound.center
        self.speed = bound.speed
        self.arena_low = float(env.BORDER_SIZE)+float(env.variation_space["agent"]["radius"].value.item())
        self.arena_high = float(env.IMG_SIZE)-self.arena_low
        self.arena = np.array([self.arena_low,self.arena_low,self.arena_high,self.arena_high])
        self.edges = (self.center-bound.half_width+.5,self.center+bound.half_width-.5)
        if not self.arena_low < self.edges[0]-.5 < self.edges[1]+.5 < self.arena_high:
            raise ValueError("The collision snap points must lie inside the native arena")
        self.doors = self.merge_doors(bound.doors)
        self.goal = self.orient(goal)
        self.radius = bound.radius
        self.outer,self.outer_truncations = self.levels(deadline,outer=True)
        self.inner,self.inner_truncations = self.levels(deadline,outer=False)

    def orient(self,xy):
        return np.asarray(xy,dtype=np.float64)[[self.normal,1-self.normal]]

    def merge_doors(self,doors):
        result = []
        for lo,hi in sorted(doors):
            lo,hi = max(self.arena_low,lo),min(self.arena_high,hi)
            if lo>hi:
                continue
            if result and lo<=result[-1][1]:
                result[-1][1] = max(result[-1][1],hi)
            else:
                result.append([lo,hi])
        return result

    def pieces(self,side,margin):
        """Produce pre-collision legal endpoint rectangles and optional normal snap."""
        low,high = self.arena_low,self.arena_high
        edge = self.edges[side]
        safe = (low,edge+margin) if side==0 else (edge-margin,high)
        strikes = (edge-margin,high) if side==0 else (low,edge+margin)
        snap = edge+(-.5 if side==0 else .5)
        yield np.array([safe[0],low,safe[1],high]),None
        for low_door,high_door in self.doors:
            if low_door-margin<=high_door+margin:
                yield np.array([low,low_door-margin,high,high_door+margin]),None
        gaps = zip([low,*[b for _,b in self.doors]],[*[a for a,_ in self.doors],high],strict=True)
        for lo,hi in gaps:
            if lo<hi and lo-margin<=hi+margin:
                yield np.array([strikes[0],lo-margin,strikes[1],hi+margin]),snap

    def disk_cover(self,outer):
        radius = self.radius+(EPS if outer else -EPS)
        gx,gy = self.goal
        cuts = np.linspace(-radius,radius,17)
        rows = []
        for a,b in zip(cuts[:-1],cuts[1:],strict=True):
            edge = (0. if a<=0<=b else min(abs(a),abs(b))) if outer else max(abs(a),abs(b))
            height = np.sqrt(max(0.,radius**2-edge**2))
            rows.append([gx+a,gy-height,gx+b,gy+height])
        return intersect(np.array(rows),self.arena)

    def levels(self,deadline,outer):
        sets = [self.disk_cover(outer)]
        margin = EPS if outer else -EPS
        displacement = self.speed+margin
        expand = np.array([-displacement,-displacement,displacement,displacement])
        truncations = 0
        for _ in range(deadline):
            targets = sets[-1]
            predecessors = [targets]
            for side in (0,1):
                constraint = self.arena.copy()
                constraint[2 if side==0 else 0] = self.center+(margin if side==0 else -margin)
                for piece,snap in self.pieces(side,margin):
                    if snap is None:
                        accepted = intersect(targets,piece)
                    else:
                        touched = (targets[:,0]<=snap+margin)&(targets[:,2]>=snap-margin)
                        accepted = targets[touched].copy()
                        accepted[:,0],accepted[:,2] = piece[0],piece[2]
                        accepted = intersect(accepted,piece)
                    predecessors.append(intersect(accepted+expand,constraint))
            reduced,truncated = compact(np.concatenate(predecessors),outer)
            sets.append(reduced)
            truncations += int(truncated)
        return sets,truncations

    @staticmethod
    def inside(q,rectangles):
        return ((rectangles[:,:2]<=q).all(-1)&(rectangles[:,2:]>=q).all(-1)).any()

    def impossible(self,xy,left):
        q = self.orient(xy)
        if not (self.arena[:2]<=q).all() or not (q<=self.arena[2:]).all():
            return False
        return not self.inside(q,self.outer[left])

    def next_choices(self,q,targets):
        side = int(q[0]>=self.center)
        step = self.speed-EPS
        region = np.r_[q-step,q+step]
        for piece,snap in self.pieces(side,-EPS):
            if snap is None:
                aim = intersect(targets,piece)
            else:
                can_snap = (targets[:,0]<=snap-EPS)&(targets[:,2]>=snap+EPS)
                aim = targets[can_snap].copy()
                aim[:,0],aim[:,2] = piece[0],piece[2]
                aim = intersect(aim,piece)
            possible = intersect(intersect(aim,region),self.arena)
            if len(possible):
                yield from .5*(possible[:,:2]+possible[:,2:])

    def witness(self,env,left):
        original = position(env)
        count = 0
        try:
            first = self.orient(original)
            horizon = next((t for t in range(left+1) if self.inside(first,self.inner[t])),None)
            if horizon is None:
                return None,count
            if not horizon:
                return ([] if np.linalg.norm(first-self.goal)<self.radius else None),count
            actions = []
            for remaining in range(horizon,0,-1):
                native = position(env)
                q = self.orient(native)
                selected = None
                for aim in self.next_choices(q,self.inner[remaining-1]):
                    command = self.orient((aim-q)/self.speed).clip(-1.,1.)
                    env._set_state(native.copy())
                    complete = bridge.step(env,[command])
                    count += 1
                    if complete:
                        return [*actions,command],count
                    if self.inside(self.orient(position(env)),self.inner[remaining-1]):
                        selected = command
                        break
                if selected is None:
                    break
                actions.append(selected)
            return None,count
        finally:
            env._set_state(original.copy())
