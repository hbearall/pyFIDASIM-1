# coding: utf-8

# In[21]:
import sys
sys.path.insert(1, '../../')
import numpy as np
import matplotlib as matplotlib
import matplotlib.pyplot as plt
import os
from pyfidasim.globals import PyFIDASIM_ROOT


from pyfidasim.impurity_cxrs_emission import impurity_cxrs_emission
matplotlib.rcParams.update({'font.size': 17.65})
plt.close('all')

from pyfidasim.start_org import start_org

# -------------------------------
# -- FIDASIM inputs -------------
# -------------------------------
FIDASIM = {}
FIDASIM['machine'] = "W7X"
FIDASIM['nbi_mass'] = 1.
FIDASIM['nbi_default'] = True
FIDASIM['ion_mass'] = 1.
FIDASIM['drz'] = 2.1
FIDASIM['phi_ran'] = [0.45*np.pi,0.55*np.pi]
FIDASIM['los_head'] = 'AEW30'
FIDASIM['los_default'] = True
FIDASIM['los_shot'] = '20180919.039'
FIDASIM['vmecID'] = 'w7x_ref_169'
FIDASIM['dlam'] = 0.01
FIDASIM['lambda_min'] = 648.
FIDASIM['lambda_max'] = 664.
FIDASIM['grid_drz'] = 0.1 # cm

spec, tables, sgrid, profiles, nbigeom, nbiparams, grid3d = start_org(FIDASIM)
nbiparams['source_arr'] = [6] #input 6 for Q7 [i.e. num_input + 1 = Q_source]
# remove outermost three LOS since these are not measured
# spec['los_lens'] = spec['los_lens'][0:-3, :]
# spec['los_vec'] = spec['los_vec'][0:-3, :]
# spec['nlos'] -= 3
spec['sigma_to_pi_ratio']=np.ones(spec['nlos'])

#Redo grid intersections because of manual change in line of sights
from pyfidasim.los import grid_intersections
spec = grid_intersections(spec, sgrid, grid3d)


from pyfidasim.toolbox import plot_profiles
plot_profiles(profiles)

# get intersection between LOS and NBI
from pyfidasim.los import nbi_intersection
R_los, Z_los, phi_los, distance = nbi_intersection(spec, nbigeom, nbiparams['source_arr'])


from pyfidasim.los import plot_los
ax1, fig1=plot_los(sgrid, grid3d, spec, plot_crossed_cells=False)
from pyfidasim.toolbox import rotate_uvw
for isource in nbiparams['source_arr']:
    source = nbigeom['sources'][isource]
    ray = np.array([-800.,0,0])
    ray_xyz = rotate_uvw(nbigeom[source]['Arot'], nbigeom[source]['Brot'], ray)
    pos_xyz = nbigeom[source]['source_position']
    ax1.scatter([pos_xyz[0]],[pos_xyz[1]],[pos_xyz[2]],color='k')
    ax1.plot([pos_xyz[0],pos_xyz[0]+ray_xyz[0]],[pos_xyz[1],pos_xyz[1]+ray_xyz[1]],[pos_xyz[2],pos_xyz[2]+ray_xyz[2]],color='k')
from pyfidasim.toolbox import set_aspect_equal_3d
set_aspect_equal_3d(ax1)
ax1.set_xlabel('X [cm]')
ax1.set_ylabel('Y [cm]')
ax1.set_zlabel('Z [cm]')
from matplotlib import rcParams
rcParams['axes.labelpad'] = 15
ax1.view_init(33,-170) 

# ----------------------------
# -- run FIDASIM -------------
# ----------------------------

from pyfidasim.pyfidasim import calc_attenuation

## first run FIDASIM only for the NBI simultion. This is needed for the plot of the "ionization profile".
grid3d,spec=calc_attenuation(profiles, nbigeom, nbiparams, spec, sgrid, grid3d,tables, \
                             nmarker=5000, monte_carlo=True,halo=False)
for i in nbiparams['source_arr']:        
    # this is for the standard active NBI simulation
    source = nbigeom['sources'][i]
    print('total flux of neutrals launched:',nbiparams[source]['nneutrals'])
## plot ionization profile
plt.figure()
plt.plot(sgrid['flux_ra'],sgrid['deposition'],label='only NBI')
print('Total ionization rate of NBI neutrals:', np.sum(sgrid['flux_dvol']*sgrid['deposition']))


## now run FIDASIM including the HALO calculation.
calc_attenuation(profiles, nbigeom, nbiparams, spec, sgrid, grid3d,tables, \
                             nmarker=5000, monte_carlo=True,halo=True,calc_photon_origin=True)

## continue plotting the ionization profile
plt.plot(sgrid['flux_ra'],sgrid['deposition'],label='NBI+Halo')
plt.legend(fontsize=14)
plt.xlim([0.,1.2])
plt.xlabel('r/a')
plt.ylim(bottom=0)
plt.ylabel(r'particles/s/cm$^{3}$')
plt.tight_layout()
print('Total ionization rate of NBI+Halo neutrals:', np.sum(sgrid['flux_dvol']*sgrid['deposition']))



##-------------------------------------------------------------
## plot the 2D plot of the radial resoltuion (the origin of photons")
##-------------------------------------------------------------
plt.figure()
plt.title('Point Spread Function')
for ilos in range(spec['nlos']):
    if ilos%4==0:
        data=np.sum(spec['photon_origin'][:,ilos,:,:],axis=(0))
        plt.contour(sgrid['R'],sgrid['Z'],np.transpose(data),cmap='plasma')
isurf = np.argmin(np.abs(sgrid['s_surf'] - 1.))
iphi=int(sgrid['nphi']/2) ## consider a phi-angle in the middle of sgrid
plt.plot(sgrid['Rsurf'][isurf, iphi, :],sgrid['Zsurf'][isurf, iphi, :],color='gray',lw=0.5) 
  
plt.xlabel('R [cm]')
plt.ylabel('Z [cm]')
plt.tight_layout()


## --------------------------------------------------------------
## ------------------ plot density on polar coordinates -----------
## --------------------------------------------------------------
fig, ax = plt.subplots(subplot_kw=dict(projection='polar'))
dens_plot=np.log10(np.sum(grid3d['density'][0:3,0,:,int(grid3d['nZ']/2.),:],axis=0))
ax.contourf(grid3d['phi_c'],grid3d['R_c'],dens_plot,cmap='jet')
fig.tight_layout()
ax.set_ylim([0,max(grid3d['R_c'])])
ax.set_thetamin(50)
ax.set_thetamax(125)


## --------------------------------------------------------------
## ------------------ plot density on polar coordinates -----------
## --------------------------------------------------------------
fig, ax = plt.subplots(subplot_kw=dict(projection='polar'))
dens_plot=np.log10(grid3d['density'][3,0,:,int(grid3d['nZ']/2.),:])
ax.contourf(grid3d['phi_c'],grid3d['R_c'],dens_plot,cmap='plasma')
fig.tight_layout()
ax.set_ylim([0,max(grid3d['R_c'])])
ax.set_thetamin(50)
ax.set_thetamax(125)





plt.figure()
plt.plot([0,1],[0,0],'k--')
plt.plot(sgrid['flux_ra'],grid3d['cx_power']*1.e3,label='halo CX losses')
plt.plot([0,1],[0,0],'k--')
plt.xlim(0,1.)
plt.legend(fontsize=14)
#plt.ylim(bottom=0)
plt.xlabel('r/a')
plt.ylabel(r'$10^{-3}$MW/m$^3$')
plt.tight_layout()
# plt.savefig('PLOTS/halo_cx_losses.png')

# --------------------------------------------
# -- Calculate the impurity emission ---------
# --------------------------------------------
zimp = 6
profiles['imp_dens'] = profiles['dene'] * \
    (profiles['zeff'] - 1) / (zimp**2 - zimp)

directory= os.path.join(PyFIDASIM_ROOT,'tables/')

from pyfidasim.impurity_cxrs_emission_ncdf import impurity_cxrs_emission_ncdf
impurity_intensity = impurity_cxrs_emission_ncdf(profiles, nbigeom, nbiparams, spec, grid3d, zimp=zimp,directory=directory)


plt.figure()
plt.plot(R_los, np.sum(impurity_intensity[:, :, :], axis=(1, 2)) * 10, label='CVI*10')
plt.plot(R_los, np.sum(spec['intens'][0:2, :, :],
                       axis=(0, 2)) * spec['dlam'], label='beam emission')
plt.legend(fontsize=16)
plt.xlabel('R [cm]')
plt.ylabel(r'intensity [ph/(s sr m$^2$)]')
plt.ylim(bottom=0)
plt.tight_layout()
# plt.savefig('beam_emission_and_CVI_intensity_profiles.png')

fig = plt.figure()
ax = fig.add_subplot(111)
xloc = np.arange(4)
yy = np.mean(impurity_intensity[:, :, 0], axis=(0))
width = 0.35
rects1 = ax.bar(xloc - 0.5 * width, yy, width,
                error_kw=dict(elinewidth=2, ecolor='red'))
yy = np.mean(impurity_intensity[:, :, 1], axis=(0))
rects2 = ax.bar(xloc + 0.5 * width, yy, width,
                error_kw=dict(elinewidth=2, ecolor='red'))
ax.legend((rects1[0], rects2[0]), ('n=1', 'n=2'))

xTickMarks = ['full', 'half', 'one third', 'halo']
ax.set_xticks(xloc)
xtickNames = ax.set_xticklabels(xTickMarks)

ax.set_ylabel(r'intensity [ph/(s sr m$^2$)]')
plt.tight_layout()


# -----------------------------
# Plot Beam Emission spectra
# -----------------------------
plt.figure()
ilos = 10
label = ['full', 'half', 'one third', 'halo']
for j in range(4):
    plt.plot(spec['wavel'], spec['intens'][j, ilos, :]/1.e18, label=label[j])
lg=plt.legend(fontsize=14,title='FIDASIM for: '+spec['losname'][ilos])
lg.get_title().set_fontsize(14)
plt.xlabel('wavelength [nm]')
plt.ylabel(r'$10^{18}$ph/(s sr nm m$^2$)')
plt.ylim(bottom=0.)
plt.xlim([spec['lambda_min'], spec['lambda_max']])
plt.tight_layout()
# plt.savefig('PLOTS/beam_emission_spectra.png')


# -----------------------------
# Plot Radial density profile
# -----------------------------
plt.figure()
# sum over all 6 atomic levels:
# density_rzphi=np.sum(grid3d['density'][:,:,:,:,:],axis=1)
density_rzphi = grid3d['density'][:, 0, :, :, :]
# integrate over Z and phi directions
density_r = np.zeros([4, grid3d['nR']])
for j in range(4):
    density_r[j, :] = np.sum(density_rzphi[j, :, :, :], axis=(
        1, 2)) * grid3d['dZ'] * grid3d['dphi']  # *grid3d['R_c'][:]

# plot density for the three BES components
name = ['full', 'half', 'one third', 'halo']
for j in range(4):
    plt.plot(grid3d['R_c'], density_r[j, :], label=name[j])

plt.legend(fontsize=14)
plt.xlabel('R [cm]')
plt.ylabel(r'n=1 beam density $[cm^{-3}]$')
plt.xlim(left=500)
plt.tight_layout()
