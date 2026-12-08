"""Run with %run -i AE352_final_export.py after nonlinear validation.
Export the actual nonlinear histories, report figures and numerical evidence.
Does not change controller, parameters or the existing notebook.
"""
from pathlib import Path
import zipfile
import json
import numpy as np
import matplotlib.pyplot as plt

out = Path('AE352_results_final')
out.mkdir(exist_ok=True)
assert np.allclose([m,Ixx,Iyy,Izz], [1.4347,.01662,.01719,.03089], rtol=0, atol=1e-8), 'Run with final physical inputs first.'
assert all(np.isfinite(a).all() for a in (XH,XC,XM,UH,UC,UM,VH,VC,VM)), 'Nonfinite history'
assert np.isfinite(contact_time) and np.isfinite(contact_vz), 'Touchdown not verified'
assert all(np.min(u)>=0 and np.max(u)<=RPM_MAX for u in (UH,UC,UM)), 'RPM out of bounds'
plt.rcParams.update({'font.size':11,'axes.titlesize':12,'axes.labelsize':11,'legend.fontsize':9,'pdf.fonttype':42})
files=[]
def save(fig, name):
    fig.tight_layout()
    for ext in ('pdf','png'):
        p=out/f'{name}.{ext}'
        fig.savefig(p,dpi=300,bbox_inches='tight'); files.append(p)
    plt.close(fig)

def grid(ax,x,y,title):
    ax.set(xlabel=x,ylabel=y,title=title); ax.grid(alpha=.25)

fig,ax=plt.subplots(figsize=(6.4,3.6)); ax.plot(tH,XH[:,2],label='Actual'); ax.plot(tH,dH[:,2],'--',label='Reference'); ax.axvspan(8,128,alpha=.08,label='120 s hold'); grid(ax,'Time (s)','Altitude (m)','PG1: Takeoff and hover'); ax.legend(); save(fig,'fig01_hover_altitude')
fig,ax=plt.subplots(figsize=(4.6,4.2)); ax.plot(XC[:,0],XC[:,1],label='Actual'); ax.plot(dC[:,0],dC[:,1],'--',label='Reference'); ax.set_aspect('equal'); grid(ax,'Inertial x (m)','Inertial y (m)','PG2: Circular flight'); ax.legend(); save(fig,'fig02_circle_trajectory')
fig,axs=plt.subplots(2,1,figsize=(6.4,4.5),sharex=True); axs[0].plot(tC,np.linalg.norm(XC[:,:2],axis=1),label='Actual'); axs[0].axhline(2,ls='--',label='Reference'); axs[1].plot(tC,np.linalg.norm(VC[:,:2],axis=1)); axs[1].axhline(.5,ls='--'); grid(axs[0],'','Radius (m)','PG2: Tracking performance'); grid(axs[1],'Time (s)','Speed (m/s)',''); axs[0].legend(); save(fig,'fig03_circle_performance')
# Report only free flight through the interpolated first contact in position/attitude plots.
j=np.searchsorted(tM,contact_time,side='right')-1
a=(contact_time-tM[j])/(tM[j+1]-tM[j]); xcontact=XM[j]+a*(XM[j+1]-XM[j]); xcontact[2]=0
vcontact=VM[j]+a*(VM[j+1]-VM[j]); tc=np.r_[tM[:j+1],contact_time]; xx=np.vstack([XM[:j+1],xcontact]); vv=np.vstack([VM[:j+1],vcontact]);
fig=plt.figure(figsize=(5.4,4.5)); ax=fig.add_subplot(111,projection='3d'); ax.plot(xx[:,0],xx[:,1],xx[:,2],label='Actual'); ax.scatter(*xx[0,:3],label='Start'); ax.scatter(*xx[-1,:3],label='Contact'); ax.set(xlabel='x (m)',ylabel='y (m)',zlabel='z (m)',title='PG3: Mission trajectory'); ax.set_box_aspect((5,5,2)); ax.legend(); save(fig,'fig04_full_mission_trajectory')
fig,ax=plt.subplots(figsize=(6.4,3.7)); ax.plot(tc,xx[:,:3]); ax.legend(['x','y','z']); grid(ax,'Time (s)','Position (m)','PG3: Position history'); save(fig,'fig05_full_mission_position')
fig,ax=plt.subplots(figsize=(6.4,3.7)); ax.plot(tc,np.degrees(xx[:,6:9])); ax.legend(['Roll','Pitch','Yaw']); grid(ax,'Time (s)','Angle (deg)','PG3: Attitude history'); save(fig,'fig06_full_mission_attitude')
fig,ax=plt.subplots(figsize=(6.4,3.7)); mask=tc>=31; ax.plot(tc[mask],xx[mask,2],label='Altitude'); ax.scatter(contact_time,0,label='First contact'); grid(ax,'Time (s)','Altitude (m)','PG3: Descent to first contact'); ax.legend(); save(fig,'fig07_landing_performance')
fig,ax=plt.subplots(figsize=(6.4,3.7)); vals=[*energies,sum(energies)]; bars=ax.bar(['Hover','Circle','Mission','Combined'],vals); ax.bar_label(bars,fmt='%.2f',padding=3); ax.axhline(usable,ls='--',label='Usable battery energy'); ax.set_ylim(0,usable*1.12); grid(ax,'','Estimated energy (Wh)','ER3: Energy budget'); ax.legend(); save(fig,'fig08_power_endurance')
fig,axs=plt.subplots(2,1,figsize=(6.4,4.8)); axs[0].plot(tc,np.linalg.norm(vv[:,:2],axis=1),label='Horizontal speed');
for k,stop in enumerate(('stop1','stop2')):
    ids=np.flatnonzero(phaseM==stop); axs[0].axvspan(tM[ids[0]],tM[ids[-1]]+DT,alpha=.18,label='Commanded stops' if k==0 else None)
axs[0].legend(); grid(axs[0],'Time (s)','Speed (m/s)','Intermediate stops'); mask=tc>=37; axs[1].plot(tc[mask],np.abs(vv[mask,2]),label='Vertical speed'); axs[1].axhline(.01,ls='--',label='Touchdown limit'); axs[1].scatter(contact_time,abs(contact_vz),label=f'Contact: {abs(contact_vz):.5f} m/s'); grid(axs[1],'Time (s)','Speed magnitude (m/s)','Landing near first contact'); axs[1].legend(); save(fig,'fig09_mission_speed_validation')
fig,axs=plt.subplots(3,1,figsize=(6.4,6.5));
for ax,t,u,title in zip(axs,(tH,tC,tM),(UH,UC,UM),('Hover','Circle','Mission')):
    ax.plot(t,u); ax.axhline(RPM_MAX,ls='--',label='RPM limit'); grid(ax,'Time (s)','RPM',title); ax.set_ylim(0,RPM_MAX*1.05)
axs[0].legend(); save(fig,'fig10_rotor_commands')
# Save numerical histories for reproducibility. Mission includes post-contact free-flight samples as used in energy estimate.
for name,t,x,u,v,d in [('hover',tH,XH,UH,VH,dH),('circle',tC,XC,UC,VC,dC),('mission',tM,XM,UM,VM,dM)]:
    p=out/f'{name}_history.csv'; np.savetxt(p,np.column_stack((t,x,v,u,d)),delimiter=',',header='t,x,y,z,v1,v2,v3,roll,pitch,yaw,p,q,r,vIx,vIy,vIz,N1,N2,N3,N4,xd,yd,zd,vIxd,vIyd,vIzd,rolld,pitchd,yawd,pd,qd,rd',comments=''); files.append(p)
metrics={'mass_kg':float(m),'inertia_kg_m2':[float(Ixx),float(Iyy),float(Izz)],'hover_rpm':float(rpm_hover),'hover_duration_s':120.,'hover_mean_altitude_m':float(XH[phaseH=='hover',2].mean()),'hover_max_altitude_error_m':float(np.max(np.abs(XH[phaseH=='hover',2]-1))),'circle_mean_radius_m':float(np.linalg.norm(XC[:,:2],axis=1).mean()),'circle_mean_speed_m_s':float(np.linalg.norm(VC[:,:2],axis=1).mean()),'circle_max_altitude_error_m':float(np.abs(XC[:,2]-1).max()),'mission_scheduled_duration_s':float(tM[-1]),'first_contact_time_s':float(contact_time),'contact_position_m':xcontact[:3].tolist(),'contact_vertical_speed_m_s':float(contact_vz),'contact_horizontal_speed_m_s':float(np.linalg.norm(vcontact[:2])),'mission_min_rpm':float(UM.min()),'mission_max_rpm':float(UM.max()),'energy_wh':[float(e) for e in energies],'total_energy_wh':float(sum(energies)),'usable_energy_wh':float(usable),'peak_estimated_current_a':float(max(peaks))}
for leg in ('leg1','leg2'):
    ids=np.flatnonzero(phaseM==leg); a,b=ids[0],ids[-1]+1; metrics[leg+'_mean_speed_m_s']=float(np.trapezoid(np.linalg.norm(VM[a:b+1,:2],axis=1),tM[a:b+1])/(tM[b]-tM[a]))
for stop in ('stop1','stop2'):
    ids=np.flatnonzero(phaseM==stop); s=np.linalg.norm(VM[ids,:2],axis=1); metrics[stop+'_max_speed_m_s']=float(s.max()); metrics[stop+'_last_second_max_speed_m_s']=float(s[-round(1/DT):].max()); metrics[stop+'_end_speed_m_s']=float(s[-1])
p=out/'results_metrics.json'; p.write_text(json.dumps(metrics,indent=2)); files.append(p)
# Only current-run outputs included; no stale plots in the zip.
with zipfile.ZipFile('AE352_results_final.zip','w',zipfile.ZIP_DEFLATED) as z:
    for p in files: z.write(p,p.name)
print('Export complete:',out.resolve()); print('ZIP:',Path('AE352_results_final.zip').resolve()); print(json.dumps(metrics,indent=2))
