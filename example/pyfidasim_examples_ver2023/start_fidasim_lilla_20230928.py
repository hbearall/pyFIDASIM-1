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
matplotlib.rcParams.update({'font.size': 20})
plt.close('all')

# -------------------------------
# -- FIDASIM inputs -------------
# -------------------------------

# read Equilibrium from VMEC
from pyfidasim.input_preparation.W7X.equilibrium import equilibrium
sgrid = equilibrium(drz=1.,phi_ran=[0.45*np.pi,0.55*np.pi])
# read tables
from pyfidasim.cr_model import load_tables
tables = load_tables()
# Define the 3D grid used to store results
from pyfidasim.grid3d import define_grid3d
grid3d = define_grid3d(sgrid, drz=1)
# nbi geometry
from pyfidasim.input_preparation.W7X.nbi_geometry import nbi_geometry
nbigeom = nbi_geometry()

#nbigeom['Q7']['ion_source_size']=np.array([10., 10.])
#nbigeom['Q7']['focal_length']=np.array([7000., 7000.])
#nbigeom['Q7']['divergence']= np.array([0.01, 0.01]) / 180 * np.pi   
print('attention, NBI Q7 shape, divergence and focal lenght changed!')


# nbi parameters
from pyfidasim.input_preparation.W7X.nbi_parameters import nbi_parameters
nbiparams = nbi_parameters(default=True)
nbiparams['ab'] = 1.  # specify mass of hydrogen
nbiparams['source_arr'] = [6] ## NBI source 7


# -----------------------------------
# ---  LINE OF SIGHT SETUP ----------
# -----------------------------------
from pyfidasim.input_preparation.W7X.los_geometry import los_geometry
spec = los_geometry(head='AEM21_HPPS7:',default=True, new=True, file = 'losInfo_New_op2.txt')

# spec = los_geometry(head='AEM21_S7',default=True)
# spec = los_geometry(head='AEA21_A',default=True)



# remove innermost three LOS since these are not measured

'''
spec['los_lens'] = spec['los_lens'][0:-4, :]
spec['los_vec'] = spec['los_vec'][0:-4, :]
spec['losname'] =spec['losname'][0:-4]
spec['nlos'] -= 4
'''
print(spec['losname'])
 
# calculate the distance a given los intersects with a given cell.
spec['dlam'] = 0.01
spec['lambda_min'] = 652.
spec['lambda_max'] = 662.
spec['wavel'] = np.arange(spec['lambda_min'], spec['lambda_max'], spec['dlam'])
spec['nlam'] = len(spec['wavel'])
#spec['sigma_to_pi_ratio']=np.ones(spec['nlos'])

#Redo grid intersections because of manual change in line of sights
from pyfidasim.los import grid_intersections
spec = grid_intersections(spec, sgrid, grid3d)
# get intersection between LOS and NBI
from pyfidasim.los import nbi_intersection
R_los, Z_los, phi_los, distance = nbi_intersection(spec, nbigeom, nbiparams['source_arr'])

# define profiles
from pyfidasim.input_preparation.W7X.plasma_profiles_from_hdf5 import plasma_profiles_from_hdf5 
profiles = plasma_profiles_from_hdf5()
profiles['ai'] = 1.  # specify mass of hydrogen
from pyfidasim.toolbox import plot_profiles
plot_profiles(profiles)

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


## -------------------------------------------------------
## --- Redefine flux_s grid with higher resolution -------
## -------------------------------------------------------
flux_s_old=sgrid['flux_s']
sgrid['flux_ds']=0.005
sgrid['flux_s'] = np.arange(sgrid['flux_ds'],1.2,sgrid['flux_ds'])
sgrid['flux_ra'] = np.sqrt(sgrid['flux_s'])
sgrid['flux_nr'] = len(sgrid['flux_s'])
sgrid['flux_ns'] = sgrid['flux_nr'] 
sgrid['flux_dvol']=np.interp(sgrid['flux_s'],flux_s_old,sgrid['flux_dvol'])
sgrid['flux_s_min'] = sgrid['flux_s'][0]-0.5*sgrid['flux_ds'] 




# ----------------------------
# -- run FIDASIM -------------
# ----------------------------
from pyfidasim.pyfidasim import calc_attenuation
## first run FIDASIM only for the NBI simultion. This is needed for the plot of the "ionization profile".
grid3d,spec=calc_attenuation(profiles, nbigeom, nbiparams, spec, sgrid, grid3d,tables, \
                             nmarker=1000000, monte_carlo=True,halo=False,calc_resolution_in_s=True,calc_photon_origin=True)



'''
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
'''




## -------------------------------------------------------------------
## ---------- Map Density on line of sight and calcuate resolution ---
## -------------------------------------------------------------------
npos_max=len(spec['s_per_grid_intersection'][0,:])
density_along_los=np.zeros((spec['nlos'],npos_max))

## this defines the resolution plot resolution
nr_plot=150
ra_grid=np.linspace(0,1,num=nr_plot)
resolution=np.zeros((spec['nlos'],nr_plot))



for ilos in range(spec['nlos']):
    for ipos in range(npos_max):
        ## define NBI density along LOS
        index=spec['los_grid_intersection_indices'][ilos,ipos,:]
        density_along_los[ilos,ipos]=np.sum(grid3d['density'][:,:,index[0],index[1],index[2]],axis=(0,1))
        
        ## fill the resolution plot
        ra=np.sqrt(spec['s_per_grid_intersection'][ilos, ipos])
        ii=np.argmin(np.abs(ra_grid-ra))
        resolution[ilos,ii]+=density_along_los[ilos,ipos]
        
    ## Normalize the density along LOS
    density_along_los[ilos,:]/=np.max(density_along_los[ilos,:]) 
    ## Normalize the resolution data
    resolution[ilos,:]/=np.max(resolution[ilos,:])
    
    
## plot the resolution using the "new method"
plt.figure()
import matplotlib as mpl
colormap = mpl.cm.Dark2.colors
chords = [0,1,3,4,5]

for ilos in chords:    
    plt.plot(ra_grid,resolution[ilos,:],color=colormap[ilos])
    plt.xlabel('r/a')
    plt.ylabel('rel. intensity')
    plt.ylim(bottom=0)
    plt.tight_layout()    
    

## plot s-along LOS combined with the NBI density distribution along the LOS
plt.figure()

from pyfidasim.los import calc_s_along_los
for ilos in chords:    
    dl = spec['dl_per_grid_intersection'][ilos, :]
    s = spec['s_per_grid_intersection'][ilos, :]
    distance_along_los_arr=spec['full_los_length'][ilos]-np.sum(dl)+np.cumsum(dl)-0.5*dl
    plt.plot(distance_along_los_arr,np.sqrt(s),color=colormap[ilos])

    
    ## plot s-along los
    dist_arr,xyz_arr,s_arr=calc_s_along_los(spec['los_lens'][ilos,:],spec['los_vec'][ilos,:],sgrid,dl=0.1) 
    plt.plot(dist_arr,np.sqrt(s_arr),color=colors[t])
    
    ## plot NBI density along LOS
    ra_val=np.min(np.sqrt(s_arr))
    index=density_along_los[ilos,:] >0
    plt.plot(distance_along_los_arr[index],ra_val+density_along_los[ilos,index]*0.1,color=colors[t])

    plt.fill_between(distance_along_los_arr[index],np.zeros(np.sum(index))+ra_val,ra_val+density_along_los[ilos,index]*0.1,color=colors[t],alpha=0.4)

    plt.xlabel('distance along LOS [cm]')
    plt.ylabel('r/a')
    plt.ylim([0,1])
    plt.tight_layout()
    t +=1



##-------------------------------------------------------------
## plot the 2D plot of the radial resoltuion (the origin of photons")
##-------------------------------------------------------------

if len(spec['photon_origin'][0,0,0,:])>1:
    plt.figure()
    plt.title('Point Spread Function')
    for ilos in range(spec['nlos']):
        #if ilos%4==0:
        data=np.sum(spec['photon_origin'][:,ilos,:,:],axis=(0))
        plt.contour(grid3d['R_c'],grid3d['Z_c'],np.transpose(data),cmap='plasma')

    iphi=np.argmin(np.abs(sgrid['phi']-np.mean(phi_los))) ## consider a phi-angle close to the LOS-NBI intersection
    for isurf in [0.6,0.2,0.4,0.6,0.8,1.]:
        isurf = np.argmin(np.abs(sgrid['s_surf'] - isurf))    
        plt.plot(sgrid['Rsurf'][isurf, iphi, :],sgrid['Zsurf'][isurf, iphi, :],color='gray',lw=0.5) 
      
    plt.xlabel('R [cm]')
    plt.ylabel('Z [cm]')
    plt.tight_layout()

if len(spec['resolution_in_s'][0,:])>1:
    
    ## -------------------------------------------------------
    ## define fiber function on s-grid for the convolution
    ## -------------------------------------------------------
    dfiber=0.06 #cm
    magnification=12. ## to be checked

    dra_per_cm=1./50. ## approximation (1 ra /effective radius)  
    dra_fiber_at_nbi=dfiber*magnification*dra_per_cm 

    
    ## define linearly spaced s-grid
    nr_linear_grid=2001
    linear_ragrid=np.linspace(0.,1.,num=nr_linear_grid)
    
    ## fiber image radius at the NBI intersection plane
    rfiber=0.5*dra_fiber_at_nbi
    ## calculate opening angle of a circle segment
    arg=(rfiber-np.abs(linear_ragrid-np.mean(linear_ragrid)))/rfiber
    index=(arg > 0) & (arg <=1)
    omega=np.ones(nr_linear_grid)*np.pi
    omega[index]=2.*np.arccos(arg[index])
    # determine the area of this segment
    A_segment=0.5*(omega-np.sin(omega))*(rfiber*0.5)**2
    # calculate the area of a full circle
    A_circle=np.pi*(rfiber*0.5)**2
    ## consider the area of the individual segments to construct the "fiber function"
    fiber_fun=A_circle-2*A_segment
    fiber_fun/=np.max(fiber_fun)
    

    plt.figure()
    plt.plot(linear_ragrid,fiber_fun)
    plt.xlabel('r/a')
    plt.ylabel('fiber image')    
    plt.xlim([0,1])    
    plt.tight_layout()
    
    


fig, (ax1,ax2) = plt.subplots(nrows = 2)
chords = [0,1,3,4,5]
colors = ['C0','C1','C2','C3','C4','C5']
t = 0
for ilos in chords:    
    dl = spec['dl_per_grid_intersection'][ilos, :]
    s = spec['s_per_grid_intersection'][ilos, :]
    distance_along_los_arr=spec['full_los_length'][ilos]-np.sum(dl)+np.cumsum(dl)
    ax1.plot(distance_along_los_arr,np.sqrt(s),color=colors[t])
    

    ## plot s-along los
    dist_arr,xyz_arr,s_arr=calc_s_along_los(spec['los_lens'][ilos,:],spec['los_vec'][ilos,:],sgrid,dl=0.1) 
    ax1.plot(dist_arr,np.sqrt(s_arr),color=colors[t])
    
    ## plot NBI density along LOS
    ra_val=np.min(np.sqrt(s_arr))# np.interp(distance[ilos],dist_arr,np.sqrt(s_arr))
    index=density_along_los[ilos,:] >0
    ax1.plot(distance_along_los_arr[index],ra_val+density_along_los[ilos,index]*0.1,color=colors[t])

    ax1.fill_between(distance_along_los_arr[index],np.zeros(np.sum(index))+ra_val,ra_val+density_along_los[ilos,index]*0.1,color=colors[t],alpha=0.4)

    ax1.set_xlabel('distance along LOS [cm]')
    ax1.set_ylabel('r/a')
    ax1.set_ylim([0,1])
    # ax1.tight_layout()
    t +=1
    
    # plt.figure() 

t=0
for ilos in chords:
    t+=1
    ## interpolate on the linear grid
    yplot2=np.interp(linear_ragrid,sgrid['flux_ra'],spec['resolution_in_s'][ilos,:])
    nsmooth=int(0.01/np.mean(np.diff(linear_ragrid))) ## 0.01 ra
    #yplot2=smooth(yplot2, window_len=nsmooth)
    ## convolute with the fiber function (width)
    if False:
        ## convolute the resolution with the fiber function
        yplot2=np.convolve(yplot2,fiber_fun,mode='same')
    ## plot
    ax2.plot(linear_ragrid,yplot2/np.max(yplot2), label = 'los # %d'%t)
ax2.set_xlabel('r/a')
ax2.set_ylabel('Intensity [arb. units]')
ax2.set_xlim([0,1])
ax2.set_ylim(bottom=0)
# ax2.grid()
# ax2.legend(fontsize=12)
# plt.tight_layout()        
        

print(np.shape(grid3d['density']))
## --------------------------------------------------------------
## ------------------ plot density on polar coordinates -----------
## --------------------------------------------------------------
fig, ax = plt.subplots(subplot_kw=dict(projection='polar'))
dens_plot=np.log10(np.sum(grid3d['density'][0:2,0,:,int(grid3d['nZ']/2.),:],axis=0))
ax.contourf(grid3d['phi_c'],grid3d['R_c'],dens_plot,cmap='jet')
fig.tight_layout()
ax.set_ylim([0,max(grid3d['R_c'])])
ax.set_thetamin(50)
ax.set_thetamax(125)


## --------------------------------------------------------------
## ------------------ plot density on polar coordinates -----------
## --------------------------------------------------------------
fig, ax = plt.subplots(subplot_kw=dict(projection='polar'))
dens_plot=np.log10(grid3d['density'][2,0,:,int(grid3d['nZ']/2.),:])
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
plt.savefig('PLOTS/halo_cx_losses.png')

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
plt.legend(fontsize=12)
plt.xlabel('R [cm]')
plt.ylabel(r'intensity [ph/(s sr m$^2$)]')
plt.ylim(bottom=0)
plt.tight_layout()
plt.savefig('beam_emission_and_CVI_intensity_profiles.png')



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
ilos = 5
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
plt.savefig('PLOTS/beam_emission_spectra.png')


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
