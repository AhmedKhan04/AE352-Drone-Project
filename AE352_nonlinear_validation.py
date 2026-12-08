# Run after the notebook's imports, parameters, ODE and Design LQR cells.
# Uses the existing nonlinear plant and LQR; does not change model parameters.
import numpy as np
import sympy as sp
from pathlib import Path

DT = 0.01
RPM_MAX = 9250.0
F = sp.lambdify((list(state_sym), list(u_sym)), ODE(state_sym, u_sym), 'numpy', cse=True)
R_IB = sp.lambdify((theta, phi, gamma), get_R_ItoB(theta, phi, gamma), 'numpy')
K_num = np.asarray(K, dtype=float)
hover_cmd = np.asarray(u_eq, dtype=float).ravel()

def run_nonlinear(times, targets):
    # targets[:,3:6] are INERTIAL reference velocities.
    times, targets = np.asarray(times, float), np.asarray(targets, float)
    X = np.zeros_like(targets)
    U = np.zeros((len(times), 4))
    X[0] = targets[0]
    X[0, 3:6] = R_IB(*X[0, 6:9]) @ targets[0, 3:6]
    clipped = 0
    for i, target in enumerate(targets):
        s = X[i]
        yaw = s[8]
        c, sn = np.cos(yaw), np.sin(yaw)
        H = np.array([[c, sn, 0], [-sn, c, 0], [0, 0, 1]])
        error = s - target
        error[:3] = H @ (s[:3] - target[:3])
        error[3:6] = s[3:6] - R_IB(*s[6:9]) @ target[3:6]
        error[8] = (error[8] + np.pi) % (2*np.pi) - np.pi
        raw = hover_cmd - K_num @ error
        U[i] = np.clip(raw, 0, RPM_MAX)
        clipped += int(np.any(raw != U[i]))
        if i == len(times)-1:
            break
        h = times[i+1] - times[i]
        def rhs(v):
            return np.asarray(F(v, U[i]), float).ravel()
        # RK4 integration with rotor command held for one control interval.
        k1 = rhs(s)
        k2 = rhs(s + h*k1/2)
        k3 = rhs(s + h*k2/2)
        k4 = rhs(s + h*k3)
        X[i+1] = s + h*(k1+2*k2+2*k3+k4)/6
        if not np.isfinite(X[i+1]).all():
            raise RuntimeError(f'Nonfinite state at t={times[i+1]}')
    V = np.array([R_IB(*s[6:9]).T @ s[3:6] for s in X])
    print('Saturated command samples:', clipped)
    return X, U, V

def build_reference(mission=False):
    targets, phase = [], []
    current = np.zeros(12)
    def segment(j, end, duration, tag):
        for t in np.arange(round(duration/DT))*DT:
            a = t/duration
            blend = 10*a**3 - 15*a**4 + 6*a**5
            rate = (30*a*a - 60*a**3 + 30*a**4)/duration
            d = current.copy()
            d[j] += (end-current[j])*blend
            if j < 3:
                d[j+3] = (end-current[j])*rate
            elif j == 8:
                d[11] = (end-current[j])*rate
            targets.append(d)
            phase.append(tag)
        current[j] = end
    def hold(duration, tag):
        for _ in range(round(duration/DT)):
            targets.append(current.copy())
            phase.append(tag)
    segment(2, 1, 8, 'ascent')
    if mission:
        hold(2, 'initial_hold')
        segment(0, 5, 5, 'leg1')
        hold(2, 'stop1')
        segment(8, np.pi/2, 5, 'yaw')
        hold(2, 'yaw_hold')
        segment(1, 5, 5, 'leg2')
        hold(2, 'stop2')
        segment(2, 0, 8, 'landing')
    else:
        hold(120, 'hover')
    targets.append(current.copy())
    phase.append('landing' if mission else 'hover')
    return np.arange(len(targets))*DT, np.asarray(targets), np.asarray(phase)

print('\nMODEL INPUTS (verify hardware provenance separately)')
print('Mass:', m, 'kg; inertia:', Ixx, Iyy, Izz, 'kg m^2')
print('Hover RPM:', float(rpm_hover))
print('\nTEST 1: HOVER')
tH, dH, phaseH = build_reference()
XH, UH, VH = run_nonlinear(tH, dH)
hold = phaseH == 'hover'
print('Hold duration:', tH[hold][-1]-tH[hold][0])
print('Mean altitude:', XH[hold,2].mean())
print('Max altitude error:', np.max(np.abs(XH[hold,2]-1)))
print('Max horizontal speed:', np.linalg.norm(VH[hold,:2],axis=1).max())
print('RPM range:', UH.min(), UH.max())

print('\nTEST 2: CIRCLE')
tC = np.arange(6001)*DT
w = 0.5/2
dC = np.zeros((len(tC),12))
dC[:,0], dC[:,1], dC[:,2] = 2*np.cos(w*tC), 2*np.sin(w*tC), 1
dC[:,3], dC[:,4] = -0.5*np.sin(w*tC), 0.5*np.cos(w*tC)
XC, UC, VC = run_nonlinear(tC, dC)
rad = np.linalg.norm(XC[:,:2],axis=1)
print('Duration:', tC[-1])
print('Mean radius:', rad.mean(), 'max radius error:', np.abs(rad-2).max())
print('Mean altitude:', XC[:,2].mean(), 'max altitude error:', np.abs(XC[:,2]-1).max())
print('Mean horizontal speed:', np.linalg.norm(VC[:,:2],axis=1).mean())
print('RPM range:', UC.min(), UC.max())

print('\nTEST 3: MISSION')
tM, dM, phaseM = build_reference(mission=True)
XM, UM, VM = run_nonlinear(tM, dM)
print('Duration:', tM[-1], 's')
print('Final position (free-flight simulation):', XM[-1,:3])
print('Final yaw (deg):', np.degrees(XM[-1,8]))
print('RPM range:', UM.min(), UM.max())
for leg in ('leg1','leg2'):
    inds = np.flatnonzero(phaseM==leg)
    a,b = inds[0],inds[-1]+1
    print(leg,'average horizontal speed:',np.trapezoid(np.linalg.norm(VM[a:b+1,:2],axis=1),tM[a:b+1])/(tM[b]-tM[a]))
for stop in ('stop1','stop2'):
    ids = np.flatnonzero(phaseM==stop)
    speeds = np.linalg.norm(VM[ids,:2],axis=1)
    print(stop,'commanded hold (s):',len(ids)*DT,'max speed:',speeds.max(), 'max speed in last 1 s:',speeds[-round(1/DT):].max(),'end speed:',speeds[-1])
idx = np.flatnonzero((phaseM[:-1]=='landing') & (XM[:-1,2]>0) & (XM[1:,2]<=0))
contact_time = contact_vz = np.nan
if len(idx):
    j = idx[0]
    a = XM[j,2]/(XM[j,2]-XM[j+1,2])
    contact_time = tM[j]+a*(tM[j+1]-tM[j])
    contact_vz = VM[j,2]+a*(VM[j+1,2]-VM[j,2])
    print('First ground contact:',contact_time,'s; vertical speed:',contact_vz,'m/s')
    print('Landing:', 'PASS' if abs(contact_vz)<=.01 else 'FAIL')
else:
    print('Landing: NOT VERIFIED (no downward zero crossing)')
print('\nENDURANCE (existing reference-power approximation)')
P_ref = 14.8*5/(18/60)
energies=[]; peaks=[]
for name,t,u_hist in [('Hover',tH,UH),('Circle',tC,UC),('Mission',tM,UM)]:
    power = P_ref*np.mean((u_hist/float(rpm_hover))**3,axis=1)
    # Conservatively include the full scheduled mission, including post-crossing samples.
    energy = np.trapezoid(power,t)/3600
    energies.append(energy);peaks.append(power.max()/14.8)
    print(name, 'energy (Wh):',energy)
usable = .8*14.8*5.2
print('Total energy:',sum(energies),'Wh; usable:',usable,'Wh; peak estimated current:',max(peaks),'A')
print('Estimated energy budget:', 'PASS' if sum(energies)<usable else 'FAIL')
print('NOTE: energy model and physical parameters still require hardware validation.')
