import numpy as np

'''
1) Definitions
- N         : number of landmarks currently in map (grows over time)
- mu        : state mean, (3+2N)x1  -> [x, y, theta, l1x, l1y, ..., lNx, lNy]
- sigma     : state covariance, (3+2N)x(3+2N)
- u         : control [v, w] (or odometry), dt = timestep
- g(mu,u)   : nonlinear motion model (affects robot pose only)
- G         : Jacobian of g wrt robot pose
- Fx        : 3x(3+2N) = [I3 | 0]
- F         : (3+2N)x(3+2N) = I + Fx.T @ G @ Fx   (landmarks are static only robot pose changed)
- Q         : process noise, 3x3 (embedded via Fx.T @ Q @ Fx)
- z         : measurement, 1x2 per landmark [dist., angle]
- h(mu,j)   : nonlinear measurement function for landmark j
- H         : Jacobian of h, 2x(3+2N), nonzero only in robot + landmark j cols
- R         : measurement noise, 2x2
- y         : innovation = Z - h(mu_bar)  (wrap bearing to [-pi, pi])
- S         : innovation covariance, 2x2
- K         : Kalman gain, (3+2N)x2

2) Prediction
- mu_bar[:3] = g(mu[:3], u)
- sigma_bar  = F @ sigma @ F.T + Fx.T @ Q @ Fx

3) Update (loop over each detected landmark)
- y     = Z - h(mu_bar, j)
- S     = H @ sigma_bar @ H.T + R
- K     = sigma_bar @ H.T @ inv(S)
- mu    = mu_bar + K @ y
- sigma = (I - K @ H) @ sigma_bar

Notes: lidar -> cluster/extract features (corners, poles, circles) -> [r, phi].
       This code for now works under the assumption that no. of landmarks in map is already known.

# 1) Variable definition
N = 0
dt = 0.01   #Actually depends on number of iteration cycles per sec to be implemented
mu = np.zeros((3+2*N,1))
for k in range (3, 3+2*N):
    mu[k] = None    #Setting landmark values as None since they haven't been found yet
sigma = np.zeros((3+2*N, 3+2*N))
u = np.zeros((2,1))     #u[0]=v and u[1]=w
Fx = np.block([[np.eye(3), np.zeros((3, 2*N))]])
Q = np.diag([0.002, 0.002, 0.0005])
R = np.diag([0.003, 0.005])
landmarks = None    # A 2N x 2 matrix with obstacles' distance and angle as per lidar data
'''

def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi

EKF_DEFAULTS = {
    'confirm_hits': 4,
    'cand_radius': 0.2,
    'cand_min_travel': 0.25,
    'cand_min_rot': 0.35,
    'blob_hits': 5,
    'blob_min_travel': 0.5,
    'blob_min_rot': 0.5,
    'prune_range': 2.5,
    'prune_misses': 30,
    'prune_confirmed': 8,
    'gate_match': 6.0,
    'gate_new': 13.5,
    'corner_gate': 0.9,
    'duplicate_corner_dist': 0.1,
    'duplicate_round_dist': 0.5,
    'duplicate_blob_min_dist': 0.5,
    'duplicate_blob_size_factor': 0.6,
    'candidate_blob_size_factor': 0.1,
    'candidate_drift_factor': 1.5,
    'candidate_limit': 80,
    'prune_enabled': True,
    'straight_w_threshold': 1e-06,
}


class EKFSLAM:
    def __init__(self, Q, R, dt, **tuning):
        self.mu = np.zeros((3,1))
        self.sigma = np.zeros((3,3))
        self.Q = Q  # Diagonal matrix of 3x3
        self.R = R  # Diagonal matrix of 2x2
        self.dt = dt
        self.candidates = []  # NEW LINES (this + next 5): list of [x, y, hits] for detections not yet trusted as landmarks
        self.min_new_dist = 0.5  # [m] never create a landmark closer than this to an existing one (stops duplicate poles)
        self.n_dup_blocked = 0
        self.kinds, self.aux, self.sizes = [], [], []  # per-landmark: "round"/"corner"/"blob", corner bisector (world frame), object size
        self.hits, self.miss = [], []   # per landmark: times matched / consecutive in-range scans without a match
        self.n_pruned = 0
        self.n_matched = 0  # counters used only for diagnostics/tuning (how many detections were associated / became candidates / became landmarks)
        self.n_candidate_obs = 0
        self.n_created = 0
        unknown = set(tuning) - set(EKF_DEFAULTS)
        if unknown:
            raise ValueError(f"Unknown EKF settings: {sorted(unknown)}")
        for name, value in {**EKF_DEFAULTS, **tuning}.items():
            setattr(self, name, value)

    def get_N(self):
        return (self.mu.shape[0]-3)//2

    def Fx_Builder(self):
        return np.block([[np.eye(3), np.zeros((3, 2*self.get_N()))]])

    def Fxj_Builder(self, j):
        Fx = self.Fx_Builder()
        Fxj = np.block([[Fx], [np.zeros((2, Fx.shape[1]))]])
        Fxj[3:3+2, 3+2*j:3+2*j+2] = np.eye(2)
        
        return Fxj
    
    # Prediction step
    def g_and_jacobian_calc(self, u):
        Fx = self.Fx_Builder()
        theta = self.mu[2][0]
        v = u[0][0]
        w = u[1][0]
    
        # If w isn't big enough then straight line mechanics used
        if (np.abs(w) > self.straight_w_threshold):
            r = v/w
            g = np.array([-r*np.sin(theta)+r*np.sin(theta + w*self.dt), r*np.cos(theta)-r*np.cos(theta + w*self.dt), w*self.dt])
            g = np.expand_dims(g, axis=1)

            G = np.array([[0, 0, -r*np.cos(theta)+r*np.cos(theta + w*self.dt)], [0, 0, -r*np.sin(theta)+r*np.sin(theta + w*self.dt)], [0, 0, 0]])
            G = np.eye(self.mu.shape[0]) + Fx.T @ G @ Fx
            
            return G, g

        else:
            g = np.array([v * np.cos(theta) * self.dt, v * np.sin(theta) * self.dt, 0])
            g = np.expand_dims(g, axis=1)
            
            G = np.array([[0, 0, -v * np.sin(theta) * self.dt], [0, 0, v * np.cos(theta) * self.dt], [0, 0, 0]])
            G = np.eye(self.mu.shape[0]) + Fx.T @ G @ Fx
            
            return G, g

    # def prediction_update(self, u):
    def prediction_update(self, u, dt=None):  # CHANGE: added optional dt argument so the real time elapsed between odometry messages can be passed in (ROS messages do not arrive at a fixed rate). dt=None keeps the old behaviour (uses self.dt)
        if dt is not None:  # NEW LINE: only override the stored dt when a real one is supplied
            self.dt = dt  # NEW LINE: g_and_jacobian_calc() and the Q term below read self.dt, so they automatically use this step's dt without editing those functions
        G, g = self.g_and_jacobian_calc(u)
        Fx = self.Fx_Builder()

        self.mu = self.mu + Fx.T @ g
        # self.sigma = G @ self.sigma @ G.T + Fx.T @ self.Q @ Fx
        self.sigma = G @ self.sigma @ G.T + Fx.T @ (self.Q * self.dt) @ Fx  # CHANGE: process noise scaled by dt, so Q is now a noise RATE (variance per second). Previously the same Q was added no matter how long the step was
        self.mu[2][0] = wrap(self.mu[2][0])

        return

    # Update Step
    def measurement(self, j):
        delta = self.mu[3+2*j:5+2*j] - self.mu[:2]
        q = np.linalg.norm(delta)**2
        dist_est = np.sqrt(q)
        angle_est = wrap(np.arctan2(delta[1][0], delta[0][0]) - self.mu[2][0])
        z_bar = np.array([[dist_est], [angle_est]])
        
        H = np.array([[-delta[0][0]/dist_est,-delta[1][0]/dist_est,0,delta[0][0]/dist_est,delta[1][0]/dist_est], 
                      [delta[1][0]/q,-delta[0][0]/q,-1,-delta[1][0]/q,+delta[0][0]/q]])
        H = H @ self.Fxj_Builder(j)  

        return z_bar, H


    def update(self, Z, R_list=None, kinds=None, aux=None, sizes=None):
        """Z: (2K,1) stacked [range; bearing] in the robot frame.
        Optional per-detection extras (used by the shape-aware extractor):
          R_list : K x (var_range, var_bearing)   measurement noise of each detection
          kinds  : K strings  "round" | "corner" | "blob"  - detections only match landmarks of the same kind
          aux    : K floats   corner bisector direction in the robot frame (nan otherwise)
          sizes  : K floats   object extent [m]
        Without them every detection is a "round" landmark with the default R (the original behaviour)."""
        K = Z.shape[0] // 2
        matched = set()
        for k in range(K):
            z_k = Z[2*k:2*k+2]
            N = self.get_N()
            R_k = np.diag(R_list[k]) if R_list is not None else self.R
            kind = kinds[k] if kinds is not None else "round"
            aux_w = wrap(aux[k] + self.mu[2][0]) if (aux is not None and np.isfinite(aux[k])) else np.nan
            size = sizes[k] if sizes is not None else 0.0

            d_best = np.inf
            j_best = None
            for j in range(N):
                if self.kinds[j] != kind:
                    continue
                if kind == "corner" and np.isfinite(aux_w) and abs(wrap(aux_w - self.aux[j])) > self.corner_gate:
                    continue   # a different corner of the same object (its bisector points elsewhere)
                z_bar, H = self.measurement(j)
                y = z_k-z_bar
                y[1][0] = wrap(y[1][0])
                S = H @ self.sigma @ H.T + R_k
                d = (y.T @ np.linalg.inv(S) @ y)[0][0]
                if (d < d_best):
                    d_best = d
                    j_best = j

            if j_best is None or d_best > self.gate_new:
                self.confirm_then_create(z_k, R_k, kind, aux_w, size)
                continue

            if (d_best < self.gate_match):
                self.n_matched += 1
                matched.add(j_best)
                z_bar, H = self.measurement(j_best)
                y = z_k-z_bar
                y[1][0] = wrap(y[1][0])
                S = H @ self.sigma @ H.T + R_k
                K_g = self.sigma @ H.T @ np.linalg.inv(S)
                self.sigma = (np.eye(self.sigma.shape[0]) - K_g @ H) @ self.sigma
                self.sigma = 0.5*(self.sigma + self.sigma.T)

                self.mu += K_g @ y
                self.mu[2][0] = wrap(self.mu[2][0])

        self.age_landmarks(matched)
        return

    def age_landmarks(self, matched):
        """Delete spurious landmarks: an unconfirmed landmark that is close enough to be seen but keeps not being
        matched is not a static object (it was created from a ghost / a transient shape)."""
        rx, ry = self.mu[0][0], self.mu[1][0]
        drop = []
        for j in range(self.get_N()):
            if j in matched:
                self.hits[j] += 1
                self.miss[j] = 0
            elif self.prune_enabled and self.hits[j] < self.prune_confirmed and \
                    np.hypot(self.mu[3+2*j][0]-rx, self.mu[4+2*j][0]-ry) <= self.prune_range:
                self.miss[j] += 1
                if self.miss[j] >= self.prune_misses:
                    drop.append(j)
        for j in reversed(drop):
            self.remove_landmark(j)
            self.n_pruned += 1

    def remove_landmark(self, j):
        idx = [3+2*j, 4+2*j]
        self.mu = np.delete(self.mu, idx, axis=0)
        self.sigma = np.delete(np.delete(self.sigma, idx, axis=0), idx, axis=1)
        for lst in (self.kinds, self.aux, self.sizes, self.hits, self.miss):
            lst.pop(j)

    def dup_distance(self, kind, size):
        """A new landmark closer than this to an existing landmark of the same kind is treated as a duplicate."""
        if kind == "corner":
            return self.duplicate_corner_dist  # corners of one small box are only ~0.2 m apart; their bisector tells them apart
        if kind == "blob":
            return max(self.duplicate_blob_min_dist, self.duplicate_blob_size_factor * size)
        return self.duplicate_round_dist

    def confirm_then_create(self, z, R=None, kind="round", aux_w=np.nan, size=0.0):
        """A far-from-everything detection must be seen several times AT THE SAME WORLD POSITION while the robot
        moves or turns before it becomes a landmark. Static objects satisfy this; lidar ghosts (fixed in the
        sensor frame, so they slide through the world as the robot moves) do not."""
        self.n_candidate_obs += 1
        a = self.mu[2][0] + z[1][0]  # world bearing of the detection
        cx = self.mu[0][0] + z[0][0]*np.cos(a)  # where this detection would put the landmark in the map
        cy = self.mu[1][0] + z[0][0]*np.sin(a)
        dd = self.dup_distance(kind, size)
        for j in range(self.get_N()):
            if self.kinds[j] != kind:
                continue
            lx, ly = self.mu[3+2*j][0], self.mu[4+2*j][0]
            same_corner = not (kind == "corner" and np.isfinite(aux_w) and abs(wrap(aux_w - self.aux[j])) > self.corner_gate)
            if np.hypot(lx-cx, ly-cy) < dd and same_corner:
                self.n_dup_blocked += 1  # looks like an already-mapped object seen with a pose error: do not duplicate it
                return
        rx, ry, rth = self.mu[0][0], self.mu[1][0], self.mu[2][0]
        radius = self.cand_radius + (self.candidate_blob_size_factor * size if kind == "blob" else 0.0)
        for c in self.candidates:
            if c["kind"] != kind or np.hypot(c["x"]-cx, c["y"]-cy) > radius:
                continue
            if np.hypot(c["x0"]-cx, c["y0"]-cy) > self.candidate_drift_factor * radius:   # drifted away from where it was FIRST seen: not a static object
                continue
            if kind == "corner" and np.isfinite(aux_w) and np.isfinite(c["aux"]) and abs(wrap(aux_w - c["aux"])) > self.corner_gate:
                continue
            c["hits"] += 1
            c["x"] += (cx - c["x"]) / c["hits"]  # running MEAN (not an exponential average): slowly sliding ghosts leave the radius
            c["y"] += (cy - c["y"]) / c["hits"]
            blob = kind == "blob"
            moved = np.hypot(rx - c["pose"][0], ry - c["pose"][1]) >= (self.blob_min_travel if blob else self.cand_min_travel)
            turned = abs(wrap(rth - c["pose"][2])) >= (self.blob_min_rot if blob else self.cand_min_rot)
            if c["hits"] >= (self.blob_hits if blob else self.confirm_hits) and (moved or turned):
                self.candidates.remove(c)
                self.create_obstacles(z, R, kind, aux_w, size)
                self.n_created += 1
            return
        self.candidates.append(dict(x=cx, y=cy, x0=cx, y0=cy, hits=1, kind=kind, aux=aux_w, pose=(rx, ry, rth)))  # first sighting
        if len(self.candidates) > self.candidate_limit:  # keep the list bounded (drop the oldest)
            self.candidates.pop(0)

    def create_obstacles(self, z, R=None, kind="round", aux_w=np.nan, size=0.0):
        R = self.R if R is None else R
        rx, ry, rtheta = self.mu[0][0], self.mu[1][0], self.mu[2][0]
        r, phi = z[0][0], z[1][0]
        a = rtheta + phi
        lx = rx + r*np.cos(a)
        ly = ry + r*np.sin(a)

        Gp = np.array([[1, 0, -r*np.sin(a)], [0, 1, r*np.cos(a)]])
        Gz = np.array([[np.cos(a), -r*np.sin(a)], [np.sin(a), r*np.cos(a)]])
        sigma_corner_new = Gp @ self.sigma[0:3, 0:3] @ Gp.T + Gz @ R @ Gz.T
        cross = Gp @ self.sigma[0:3, :]

        sigma_new = np.diag(np.zeros(self.sigma.shape[0]+2))
        n = self.sigma.shape[0]
        sigma_new[:n,:n] = self.sigma
        sigma_new[n:n+2, n:n+2] = sigma_corner_new
        sigma_new[n:n+2, :n] = cross
        sigma_new[:n, n:n+2] = cross.T
        self.sigma = sigma_new  #Do not run an update step on this corner alone once again

        self.mu = np.vstack((self.mu, np.array([[lx], [ly]])))
        self.kinds.append(kind)
        self.aux.append(aux_w)
        self.sizes.append(size)
        self.hits.append(1)
        self.miss.append(0)

        return


'''
# 2) Prediction step
def g_and_jacobian_calc(Fx, u, theta, dt):
    v = u[0][0]
    w = u[1][0] if np.abs(u[1])> 0.01 else 0.01
    r = v/w

    g = np.array([-r*np.sin(theta)+r*np.sin(theta+w*dt), r*np.cos(theta)-r*np.cos(theta+w*dt), u[1]*dt])
    g = np.expand_dims(g, axis=1)

    G = np.array([[0, 0, -r*np.cos(theta)+r*np.cos(theta+w*dt)], [0, 0, r*np.sin(theta)-r*np.sin(theta+w*dt)], [0, 0, 0]])
    G = np.eye(3+2*N) + Fx.T @ G @ Fx
    return G, g

def prediction_update(mu, sigma, G, g, Q, Fx):
    mu_bar = mu + Fx.T @ g
    sigma_bar = G @ sigma @ G.T + Fx.T @ Q @ Fx
    mu_bar[2][0] = wrap(mu_bar[2][0])
    return mu_bar, sigma_bar

# 3) Update Step
def update_step(mu_bar, sigma_bar, R, Z, N):
    rx, ry, theta = mu_bar[0,0], mu_bar[1,0], mu_bar[2,0]
    delta = [np.zeros((2,1)) for k in range(N)]
    Ks = [np.zeros((mu_bar.shape[0], 2)) for k in range(N)]
    Hs = [np.zeros((2, mu_bar.shape[0])) for k in range(N)]
    z_bar = [None]*N
    z = [None]*N
    Fxj = None
    for k in range(N):
        mu_obstacle = mu_bar[3+2*k:3+k*2+2]
        #Block to check and initialize new obstacle with coordinates wrt robot frame
        if (mu_obstacle == [None, None]):
            mu_obstacle = np.array([rx, ry]) + Z[k][0] * np.array(np.cos(Z[k][1]+theta), np.sin(Z[k][1]+theta))
        delta = mu_obstacle - np.array([rx, ry])
        q = np.linalg.norm(delta)**2

        dist_est = np.sqrt(q)
        angle_est = wrap(np.arctan2(delta[1,0], delta[0,0]) - theta)
        z_bar[k] = np.array(([dist_est], [angle_est]))
        z[k] = np.array(([Z[k][0]], [Z[k][1]]))

        Fxj = np.block([[Fx], [np.zeros((2, Fx.shape[1]))]])
        Fxj[3:3+2, 3+2*k:3+2*k+2] = np.eye(2)

        H = np.array([[-delta[0,0]/np.sqrt(q),-delta[1,0]/np.sqrt(q),0,delta[0,0]/np.sqrt(q),delta[1,0]/np.sqrt(q)], 
                      [delta[1,0]/q,-delta[0,0]/q,-1,-delta[1,0]/q,+delta[0,0]/q]])
        H = H @ Fxj
        Hs[k] = H
        Ks[k] = sigma_bar @ H.T @ (np.linalg.inv(H@sigma_bar@H.T + R))

    mu = mu_bar
    sigma = np.eye(3+2*N)
    for k in range(1, N):
        mu += Ks[k] @ (z[k]-z_bar[k])
        sigma -= Ks[k]@Hs[k]
    sigma = sigma @ sigma_bar
    mu[2][0] = wrap(mu[2][0])
    for k in range(1, N):
        mu[2+2*k][0] = wrap(mu[2+2*k][0])    
    return mu, sigma
'''