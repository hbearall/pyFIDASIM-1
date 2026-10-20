# -*- coding: utf-8 -*-
"""
Created on Thu Aug 18 10:49:30 2022
study the sensitivity of beam components and CX spectra on the local 
fluctuation in n_e, T_e, T_i profiles.
+-5% [or 10%] of local variation is added as the corresponded 
fluctuation level to the profile.
@author: xiha
"""

import sys, os, time, h5py
sys.path.insert(1, '../../')
import numpy as np
import matplotlib as matplotlib
import matplotlib.pyplot as plt
# from mayavi import mlab
from pyfidasim.globals import PyFIDASIM_ROOT
from pyfidasim.cr_model import load_tables
from pyfidasim.input_preparation.W7X import nbi_geometry, nbi_parameters, los_geometry, equilibrium, plasma_profiles#,plasma_profiles_from_hdf5
import pyfidasim.los as los
from pyfidasim.pyfidasim import calc_attenuation
from pyfidasim.grid3d import define_grid3d
from pyfidasim.toolbox import plot_profiles, rotate_uvw, smooth
from pyfidasim.impurity_cxrs_emission_ncdf import impurity_cxrs_emission_ncdf
from scipy.signal import savgol_filter
import seaborn as sns
from scipy.interpolate import interpn, interp1d
import copy as cp
import functionsBES as bes

matplotlib.rcParams.update({'font.size': 17.45, })
plt.close('all')
cmaps = ['Reds', 'Blues', 'Greens', 'Oranges', 'Purples', 'Greys', 'PuRd', 'YlGn']
colors = plt.cm.get_cmap('Set1')

shot = '20180919.039'
t_cal = 3.5
t_start, t_stop = t_cal - 0.1, t_cal + 0.1
fluc_level = 40/100 # percentage of fluc. level to be added 
fluc_to = ['ti'] # the profile to be fluctuated, must be the key in profiles ['dene', 'te', 'ti']
#{NBI reference shots: 20181009.021@3.5s: KJM+258-vmec66; 
#                      20180919.033@4.0s: EJM+252-vmec2; 
#                      20180822.013@8.6s(NBI+ECRH): FTM+252-vmec179
#                      20180918.046@3.4s: EJM+252-vmec355
#                      20181009.043@4.5s: KJM+258-vmec339
#                      20180919.055@4.5s(NBI+ECRH), @8.2s(NBI):EJM+252-vmec348
#                      20180919.039@3.5s(NBI+ECRH), @5.5s(NBI):EJM+252-vmec169
#                      20181009.034@2.5s(NBI), @3.5s(NBI+ECRH):KJM+258-vmec-340
#
#}
savefile = True
folder0 = '\\\share.ipp-hgw.mpg.de\\documents\\xiha\\Documents\\Python_W7X\\pyFIDASIM_gitlab\\forW7X_BES\\pyFIDASIM\\Data\\RESULTS\\'
         
head = 'AEW30'
losplot = [36]
nbisource = [6]## 6: NBI source 7; 7: NBI source 8
nmarkers = [1.2e3, 1.2e3] # number of markers in either beam energy components or thermal CX emission calculation

vmecID, b0_scaling = equilibrium.get_reference_equilibrium(shot)
# read tables
tables = load_tables()
# nbi geometry
nbigeom = nbi_geometry.nbi_geometry()
#nbigeom['Q7']['ion_source_size']=np.array([10., 10.])
#nbigeom['Q7']['focal_length']=np.array([7000., 7000.])
#nbigeom['Q7']['divergence']= np.array([0.01, 0.01]) / 180 * np.pi   
# print('attention, NBI Q7 shape, divergence and focal lenght changed!')
nbiparams = nbi_parameters.nbi_parameters(shot_number = shot, t_start = t_start, t_stop = t_stop, 
                                          debug = False, default = False, fractions = None)
nbiparams['ab'] = 1.  # specify mass of hydrogen
nbiparams['source_arr'] = nbisource ## 6: NBI source 7; 7: NBI source 8
nbiparams['Q7'] = nbiparams['Q8'] if nbiparams['Q7']['power'] == 0 else nbiparams['Q7'] # copy from Q8 power and voltage

drz = 1.0 # [cm]
sgrid = equilibrium.equilibrium(progID = shot, drz=drz, phi_ran=[0.44*np.pi,0.56*np.pi])
# Define the 3D grid used to store results
grid3d = define_grid3d(sgrid, drz=drz/10, nphi = 300, r_ran = [580., 612.], z_ran = [12., 33.], phi_ran=[0.44*np.pi,0.56*np.pi])
# grid3d = define_grid3d(sgrid, drz=0.1, nphi = 1500, r_ran = [210,230], z_ran = [-10,10], phi_ran = [3*np.pi/2+np.pi/8-np.pi/32, 2*np.pi-np.pi/8.-np.pi/32])
# calculate the distance a given los intersects with a given cell.
# spec = los_geometry.los_geometry(head='AEM21_HPPS7:',default=True, new=True, file = 'Data/losInfo_New_op2.txt')
# spec1 = los_geometry.los_geometry(head='AEM21_S7',default=True)
mirror0 = bes.sightline()['mirror_xyz']#center of mirror, old: np.array([-1.9548, 5.6946, 0.2101], dtype = float)#mirror center coordinate
center_sl = bes.sightline()['center1'][[-2,-1,1]] # center of the sightline grid on the NBI#7
spec = los_geometry.los_FBES(mirror0 = mirror0, center_sl = center_sl, vmecid = vmecID, Nlos = losplot)

spec['dlam'] = 1.e-2 #nm
spec['lambda_min'] = 653. #nm
spec['lambda_max'] = 659. #nm
spec['wavel'] = np.arange(spec['lambda_min'], spec['lambda_max'], spec['dlam'])
spec['nlam'] = len(spec['wavel'])
#spec['sigma_to_pi_ratio']=np.ones(spec['nlos'])
#Redo grid intersections because of manual change in line of sights
spec = los.grid_intersections(spec, sgrid, grid3d)

# get intersection between LOS and NBI
R_los_Q7, Z_los_Q7, phi_los_Q7, distance_Q7 = los.nbi_intersection(spec, nbigeom, [6])
R_los_Q8, Z_los_Q8, phi_los_Q8, distance_Q8 = los.nbi_intersection(spec, nbigeom, [7])
xyz_los_Q7 = equilibrium.rpz_to_xyz(np.array([R_los_Q7, phi_los_Q7, Z_los_Q7]))
xyz_los_Q8 = equilibrium.rpz_to_xyz(np.array([R_los_Q8, phi_los_Q8, Z_los_Q8]))

Rplot = R_los_Q7 if nbisource == 6 else R_los_Q8
Zplot = Z_los_Q7 if nbisource == 6 else Z_los_Q8
Phiplot = phi_los_Q7 if nbisource == 6 else phi_los_Q8
Reffplot = equilibrium.get_Reff(vmecid = vmecID, xyz_sl = xyz_los_Q7/100) if nbisource == 6 else\
            equilibrium.get_Reff(vmecid = vmecID, xyz_sl = xyz_los_Q8/100)
## -------------------------------------------------------
## --- Redefine flux_s grid with higher resolution -------
## -------------------------------------------------------
flux_s_old=sgrid['flux_s']
sgrid['flux_ds']=0.001
sgrid['flux_s'] = np.arange(sgrid['flux_ds'],1.2,sgrid['flux_ds'])
sgrid['flux_ra'] = np.sqrt(sgrid['flux_s'])
sgrid['flux_nr'] = len(sgrid['flux_s'])
sgrid['flux_ns'] = sgrid['flux_nr'] 
sgrid['flux_dvol']=np.interp(sgrid['flux_s'],flux_s_old,sgrid['flux_dvol'])
sgrid['flux_s_min'] = sgrid['flux_s'][0]-0.5*sgrid['flux_ds'] 

# define profiles
# profiles = plasma_profiles_from_hdf5.plasma_profiles_from_hdf5()
profiles = plasma_profiles.get_plasma_profiles(shot, t_cal)
profiles = {k.replace('\\', ''):v for k, v in profiles.items()}# odd bug of '\\' in the keys
profiles['ai'] = 1.  # specify mass of hydrogen
profiles['shot'] = shot
# if 'denimp' not in profiles.keys(): # impurity density
zimp = tables['zimps'][0]
profiles['denimp'] = np.zeros((1, len(profiles['s'])))
profiles['denp'] = np.zeros((len(profiles['s'])))
profiles['denimp'] = np.zeros((1,len(profiles['s'])))
profiles['denimp'][0,:]=profiles['dene'] * (profiles['zeff'] - 1) / (zimp**2 - zimp)
profiles['denp']=profiles['dene'] - profiles['denimp'][0,:]*zimp
profiles1 = cp.deepcopy(profiles)
# add local fluctuation to the profile
name = ['Full', 'Half', 'One third', 'Th. CX']
cutoff = 655.7
savepath = '\\\share.ipp-hgw.mpg.de\\documents\\xiha\\Documents\\BES_W7X\\Configurations_sightline\\InterferenceFilterDetermination\\'
plt.figure(figsize = (15, 4))
linestyles = ['-', '-.', '--',':']
fluc_len = 4
for ikey in fluc_to:
    for ireff in range(len(losplot)):
        # ind0 = np.argmin(np.abs(profiles['ra'] - Reffplot[ireff]/profiles['aminor']))
        ind0 = np.where((profiles['ra'] > Reffplot[ireff]/profiles['aminor'] - 0.03) & (profiles['ra'] < Reffplot[ireff]/profiles['aminor'] + 0.03))[0]
        profiles1[ikey][ind0] = profiles[ikey][ind0] + profiles[ikey][int(ind0.mean())]*fluc_level*np.exp(-np.power(profiles['ra'][ind0] - profiles['ra'][int(ind0.mean())] , 2.) / (2*np.power(0.01, 2)))
    plot_profiles(profiles1, title = shot + '_' + str(t_cal) +'s ' + vmecID, savefig = False)
 # remove the Carbon line emission
    profiles1['denimp'] *= 0.
    profiles1['denp'] *= 0.
## first run FIDASIM only for the NBI simultion. This is needed for the plot of the "ionization profile".
    # tic = time.time()
    # grid3d,spec = calc_attenuation(profiles = profiles1, nbigeom = nbigeom, nbiparams = nbiparams, 
#                                spec = spec, sgrid = sgrid, grid3d = grid3d, tables = tables, 
#                                nmarker=nmarkers[0], monte_carlo=True, halo=False,
#                                calc_resolution_in_s=True,calc_photon_origin=True)
# print(' Simulation is done, consumed: ' + str(np.round((time.time() - tic)/60, 2)) + 'min...')
# plt.figure()
# plt.plot(sgrid['flux_ra'],sgrid['deposition'],label='only NBI')
# print('Total ionization rate of NBI neutrals:', np.sum(sgrid['flux_dvol']*sgrid['deposition']))
## now run FIDASIM including the HALO calculation.
    tic = time.time()
    grid3d,spec = calc_attenuation(profiles = profiles1, nbigeom = nbigeom, nbiparams = nbiparams, 
                     spec = spec, sgrid = sgrid, grid3d = grid3d, tables = tables, 
                     nmarker=nmarkers[1], monte_carlo=True,halo=True,calc_photon_origin=True)
    print('Simulation of halo emission is don, consumed: ' + str(np.round((time.time() - tic)/60, 2)) + 'min...')
    
    indl = np.where(spec['wavel'] < cutoff)[0]
    indl1 = np.where(spec['wavel'] > cutoff)[0]
    for ilos in range(len(losplot)):
        cfrange = np.linspace(spec['lambda_min'], cutoff-0.05, 1000)
        filter1 = np.random.randint(95, 105, len(cfrange))/100
        cfrange = np.append(cfrange, np.linspace(cutoff-0.05, cutoff+0.05, 100))
        filter1 = np.append(filter1, np.exp(np.linspace(1, -5, 100))/np.exp(1))
        filter1 /= filter1.max()
        cxfilt = savgol_filter(spec['intens'][3, ilos,]/1.e18, 59, 7)
    
        for j in range(3):
            plt.plot(spec['wavel'][indl], spec['intens'][j, ilos, indl]/1.e18, 
                      linewidth = 1.525, 
                      linestyle = linestyles[fluc_to.index(ikey)],
                      color = colors(j), 
                      label= ikey + 'fluc_' + name[j] + ': ' + str(np.round(np.sum(spec['intens'][j, ilos, indl]/1.e18), 1))+ r'[$\times10^{18}Ph/s/sr/nm/m^2$]')
        plt.plot(spec['wavel'], spec['intens'][3, ilos,]/1.e18, 
                  '.',
                  markersize = 2, 
                  label = name[3] + ': ' + str(np.round(np.sum(cxfilt[indl]), 1))+ r'[$\times10^{18}Ph/s/sr/nm/m^2$]', 
                  color = colors(j+1))
    
        plt.plot(spec['wavel'][indl], cxfilt[indl], linewidth = 1.525, linestyle = linestyles[fluc_to.index(ikey)],
                 label = 'filted ' + name[3], color = colors(3))
        lg=plt.legend(fontsize=13.5, title = 'Total. radiance: ' + r'$\lambda<$' + str(cutoff) + 'nm', loc = 'upper right')
        lg.get_title().set_fontsize(14.5)
        plt.xlabel('wavelength [nm]')
        plt.ylabel('Spec. radiance\n' + r'[$\times10^{18}Ph/s/sr/nm/m^2$]')
    
        plt.ylim([0., np.max(spec['intens'][0:3, ilos, :]/1.e18) + 0.4])
        filter1 *= np.max(spec['intens'][0:3, ilos,:]/1.e18 + 0.4)
        plt.xlim([spec['lambda_min'], 659])
        plt.xticks(np.arange(spec['lambda_min'], spec['lambda_max']+0.5, 0.5))
        plt.text(spec['lambda_min'] + 0.5, np.max(spec['intens'][1, ilos, :]/1.e18 - 0.3), vmecID + '\n' +  'NBI#Q' + str(nbisource[0]+1), fontsize = 15.5)
        plt.title('W7X#' + shot + ' ch:' + str(ilos + 1) + ' @' + str(t_cal) + 's [R:' + str(np.round(Rplot[ilos],1)) + ' Z:' + str(np.round(Zplot[ilos],1)) + ']', fontsize = 15.05)
        for j in range(3):
            plt.plot(spec['wavel'][indl1], spec['intens'][j, ilos, indl1]/1.e18, '-.', linewidth = 1.525, color = colors(j), alpha = 0.55)
        plt.plot(spec['wavel'][indl1], cxfilt[indl1], '-.', linewidth = 1.525, color = colors(3), alpha = 0.5)    
        plt.plot(cfrange, savgol_filter(filter1, 53, 1), ':', linewidth = 2.225, color = colors(6))
        plt.tight_layout()
        figname = shot + '_' + str(t_cal) +'_' + 'Q' + str(nbisource[0] + 1) + '_ch' + str(ilos+1) + 'wavelength'

        if savefile:
            if not os.path.exists('%s%s_%ss_fluc2_%s'%(folder0, str(shot), str(t_cal), ikey)):
                os.mkdir('%s%s_%ss_fluc2_%s'%(folder0, str(shot), str(t_cal), ikey))
            
            bes.save_dict_to_hdf5(grid3d, os.path.join('%s%s_%ss_fluc2_%s'%(folder0, str(shot), str(t_cal), ikey), 'grid3d.hdf5'))
            bes.save_dict_to_hdf5(spec, os.path.join('%s%s_%ss_fluc2_%s'%(folder0, str(shot), str(t_cal), ikey), 'spec.hdf5'))
            bes.save_dict_to_hdf5(sgrid, os.path.join('%s%s_%ss_fluc2_%s'%(folder0, str(shot), str(t_cal), ikey), 'sgrid.hdf5'))
            bes.save_dict_to_hdf5(profiles, os.path.join('%s%s_%ss_fluc2_%s'%(folder0, str(shot), str(t_cal), ikey), 'profiles.hdf5'))
            bes.save_dict_to_hdf5(profiles, os.path.join('%s%s_%ss_fluc2_%s'%(folder0, str(shot), str(t_cal), ikey), 'nbigeom.hdf5'))
            bes.save_dict_to_hdf5(profiles, os.path.join('%s%s_%ss_fluc2_%s'%(folder0, str(shot), str(t_cal), ikey), 'nbiparams.hdf5'))

## read spec from local folder
# tlabel = ['3.501s', '3.502s', '3.503s', '3.5s']
# fluc_label = ['ne_fluc', 'Ti_fluc', 'Te_fluc', 'no_fluc']
# filename = 'spec.hdf5'
  
# spec = {}
# for i in range(len(tlabel)):
#     f1 = h5py.File(folder0 + shot + '_' + tlabel[i] + os.sep + filename, 'r')
#     if f1['\\intens'][::].shape[1] > 1:
#         spec[fluc_label[i]] = {'wavel': f1['\\wavel'][::], 'intens': f1['\\intens'][::][:, losplot,].squeeze()}
#     else:
#         spec[fluc_label[i]] = {'wavel': f1['\\wavel'][::],'intens': f1['\\intens'][::].squeeze()}
#     f1.close()

plt.figure(figsize = (22, 9))
# for i in range(len(tlabel)):
indl = np.where(spec['wavel'] < cutoff)[0]
indl1 = np.where(spec['wavel'] > cutoff)[0]
for j in range(3):
    plt.plot(spec['wavel'], spec['intens'][j,]/1.e18,
              linewidth = 1.525,
              #linestyle = linestyles[i],
              color = colors(j),
              label = str(np.round(np.sum(spec['intens'][j, indl]/1.e18), 1)))
plt.plot(spec['wavel'], spec['intens'][3,]/1.e18,
          '.', 
          markersize = 2,
          color = colors(j+1))
plt.plot(spec['wavel'], savgol_filter(spec['intens'][3,]/1.e18, 59, 7),
          # linestyle = linestyles[i], 
          linewidth = 2.,
          color = colors(j+1),
          label = str(np.round(np.sum(spec['intens'][j+1, indl]/1.e18), 1)))
plt.xlim([653, 659])
plt.ylim(bottom = 0.)
plt.minorticks_on()
plt.tick_params(labelsize = 17.5)
plt.xlabel('wavelength [nm]', fontsize = 18)
plt.ylabel('Spec. radiance\n' + r'[$\times10^{18}Ph/s/sr/nm/m^2$]', fontsize = 18)
plt.tight_layout()
plt.title('W7X#' + shot + '_' + str(np.round(t_cal,1)) + 's [R:' + str(np.round(Rplot[0],1)) + ' Z:' + str(np.round(Zplot[0],1)) + ']', fontsize = 18)
lg=plt.legend(fontsize=13.5, 
              title = 'Total. radiance [' + r'$\lambda<$' + str(cutoff) + 'nm, '+ r'$\times10^{18}Ph/s/sr/nm/m^2$]', 
              loc = 'upper right', 
              ncol = len(t_cal))
lg.get_title().set_fontsize(14.5)

# plt.plot(sgrid['flux_ra'],sgrid['deposition'],label='NBI+Halo')
# plt.legend(fontsize=14)
# plt.xlim([0.,1.2])
# plt.xlabel('r/a')
# plt.ylim(bottom=0)
# plt.ylabel(r'particles/s/cm$^{3}$')
# plt.tight_layout()
# plt.title('neutrals ionization rate')
# print('Total ionization rate of NBI+Halo neutrals:', np.sum(sgrid['flux_dvol']*sgrid['deposition']))


## -------------------------------------------------------------------
## ---------- Map Density on line of sight and calcuate resolution ---
## -------------------------------------------------------------------
# npos_max=len(spec['s_per_grid_intersection'][0,:])
# density_along_los=np.zeros((spec['nlos'],npos_max))

# ## this defines the resolution plot resolution
# nr_plot=400
# ra_grid=np.linspace(0,1,num=nr_plot)
# resolution=np.zeros((spec['nlos'],nr_plot))

# for ilos in range(spec['nlos']):
#     for ipos in range(npos_max):
#         ## define NBI density along LOS
#         index=spec['los_grid_intersection_indices'][ilos,ipos,:]
#         density_along_los[ilos,ipos]=np.sum(grid3d['density'][:,:,index[0],index[1],index[2]],axis=(0,1))
        
#         ## fill the resolution plot
#         ra=np.sqrt(spec['s_per_grid_intersection'][ilos, ipos])
#         ii=np.argmin(np.abs(ra_grid-ra))
#         resolution[ilos,ii]+=density_along_los[ilos,ipos]
        
#     ## Normalize the density along LOS
#     density_along_los[ilos,:]/=np.max(density_along_los[ilos,:]) 
#     ## Normalize the resolution data
#     resolution[ilos,:]/=np.max(resolution[ilos,:])
    
# chords = [0, 7, 27, 55, 63]
# plt.figure()
# for ilos in chords:    
#     plt.plot(ra_grid,resolution[ilos,:],color=colors(chords.index(ilos)), label = 'ch#' + str(ilos+1))
#     plt.xlabel('r/a')
#     plt.ylabel('rel. intensity')
#     plt.ylim(bottom=0)
#     plt.legend(loc = 'upper right')
#     plt.tight_layout()    
    

## plot s-along LOS combined with the NBI density distribution along the LOS
# plt.figure()
# for ilos in chords:    
#     dl = spec['dl_per_grid_intersection'][ilos, :]
#     s = spec['s_per_grid_intersection'][ilos, :]
#     distance_along_los_arr=spec['full_los_length'][ilos]-np.sum(dl)+np.cumsum(dl)-0.5*dl
#     plt.plot(distance_along_los_arr,np.sqrt(s),color=colors(chords.index(ilos)), label = 'ch#' + str(ilos+1))
    
#     ## plot s-along los
#     dist_arr,xyz_arr,s_arr=los.calc_s_along_los(spec['los_lens'][ilos,:],spec['los_vec'][ilos,:],sgrid,dl=0.1) 
#     plt.plot(dist_arr,np.sqrt(s_arr),color=colors(chords.index(ilos)))
    
#     ## plot NBI density along LOS
#     ra_val=np.min(np.sqrt(s_arr))
#     index=density_along_los[ilos,:] >0
#     plt.plot(distance_along_los_arr[index],ra_val+density_along_los[ilos,index]*0.1,color=colors(chords.index(ilos)))

#     plt.fill_between(distance_along_los_arr[index],np.zeros(np.sum(index))+ra_val,ra_val+density_along_los[ilos,index]*0.1,
#                      color=colors(chords.index(ilos)),alpha=0.4)

#     plt.xlabel('distance along LOS [cm]')
#     plt.ylabel('r/a')
#     plt.ylim([0,1])
#     plt.legend(loc = 'upper right')
#     plt.tight_layout()

##-------------------------------------------------------------
## plot the 2D plot of the radial resoltuion (the origin of photons")
##-------------------------------------------------------------
# cmaps = ['Reds', 'Blues', 'Greens', 'Oranges', 'Purples', 'Greys', 'PuRd', 'YlGn']
# if len(spec['photon_origin'][0,0,0,:])>1:
#     f, ax = plt.subplots(figsize=(12, 12))
#     plt.title('Point Spread Function')
#     for ilos in range(spec['nlos']):
#         data=np.sum(spec['photon_origin'][0:3,ilos,:,:],axis=0)
#         plt.contour(grid3d['R_c'],grid3d['Z_c'], np.transpose(data), 
#                     levels = np.linspace(data.max()/np.e, data.max(), 6),
#                     cmap=cmaps[ilos%8])
#         plt.plot(Rplot[ilos], Zplot[ilos], 'ko', markersize = 6)
#         ax.text(Rplot[ilos]+0.1, Zplot[ilos]+0.1, str(ilos+1), 
#                 style = 'italic', fontsize = 12)
#         # data /= data.max()
#         # Rmesh, Zmesh = np.meshgrid(grid3d['R_c'], grid3d['Z_c'])
#         # g = sns.kdeplot(data = data.T.reshape(-1), 
#         #                 x = Rmesh.reshape(-1), 
#         #                 y = Zmesh.reshape(-1), 
#         #                 ax = ax, 
#         #                 fill = False,  
#         #                 gridsize = 30,
#         #                 bw_adjust = 0.3,
#         #                 alpha = 1,
#         #                 levels = np.linspace(data.max()/np.e, data.max(), 6),
#         #                 color = colors(ilos%8)
#         #                 )
#     iphi=np.argmin(np.abs(sgrid['phi']-np.mean(Phiplot))) ## consider a phi-angle close to the LOS-NBI intersection
#     # for isurf in [0.1,0.2,0.4,0.6,0.8,1.]:
#     #     isurf = np.argmin(np.abs(sgrid['s_surf'] - isurf))    
#     for isurf in range(0, len(sgrid['s_surf'])):
#         plt.plot(sgrid['Rsurf'][isurf, iphi, :],sgrid['Zsurf'][isurf, iphi, :],color='gray',lw=0.5) 
#     isurf = np.argmin(np.abs(sgrid['s_surf'] - 1.))
#     plt.plot(sgrid['Rsurf'][isurf, iphi, :],sgrid['Zsurf'][isurf, iphi, :],color='k',lw=0.9) 
#     plt.xlabel('R [cm]')
#     plt.ylabel('Z [cm]')
#     plt.tight_layout()

# if len(spec['resolution_in_s'][0,:])>1:
    
#     ## -------------------------------------------------------
#     ## define fiber function on s-grid for the convolution
#     ## -------------------------------------------------------
#     dfiber=0.06 #cm
#     magnification=10. ## to be checked

#     dra_per_cm=1./50. ## approximation (1 ra /effective radius)  
#     dra_fiber_at_nbi=dfiber*magnification*dra_per_cm 

    
#     ## define linearly spaced s-grid
#     nr_linear_grid=2001
#     linear_ragrid=np.linspace(0.,1.,num=nr_linear_grid)
    
#     ## fiber image radius at the NBI intersection plane
#     rfiber=0.5*dra_fiber_at_nbi
#     ## calculate opening angle of a circle segment
#     arg=(rfiber-np.abs(linear_ragrid-np.mean(linear_ragrid)))/rfiber
#     index=(arg > 0) & (arg <=1)
#     omega=np.ones(nr_linear_grid)*np.pi
#     omega[index]=2.*np.arccos(arg[index])
#     # determine the area of this segment
#     A_segment=0.5*(omega-np.sin(omega))*(rfiber*0.5)**2
#     # calculate the area of a full circle
#     A_circle=np.pi*(rfiber*0.5)**2
#     ## consider the area of the individual segments to construct the "fiber function"
#     fiber_fun=A_circle-2*A_segment
#     fiber_fun/=np.max(fiber_fun)

#     plt.figure()
#     plt.plot(linear_ragrid,fiber_fun)
#     plt.xlabel('r/a')
#     plt.ylabel('fiber image')    
#     plt.xlim([0,1])    
#     plt.tight_layout()

#     plt.figure() 
#     t=0
#     for ilos in chords:
#         t+=1
#         ## interpolate on the linear grid
#         yplot2=np.interp(linear_ragrid,sgrid['flux_ra'],spec['resolution_in_s'][ilos,:])
#         nsmooth=int(0.01/np.mean(np.diff(linear_ragrid))) ## 0.01 ra
#         #yplot2=smooth(yplot2, window_len=nsmooth)
#         ## convolute with the fiber function (width)
#         if False:
#             ## convolute the resolution with the fiber function
#             yplot2=np.convolve(yplot2,fiber_fun,mode='same')
#         ## plot
#         plt.plot(linear_ragrid,yplot2/np.max(yplot2), label = 'los # %d'%t)
#     plt.xlabel('r/a')
#     plt.ylabel('Intensity [arb. units]')
#     plt.xlim([0,1])
#     plt.ylim(bottom=0)
#     plt.grid()
#     plt.legend(fontsize=12)
#     plt.tight_layout()        
      

# ## --------------------------------------------------------------
# ## ------------------ plot density on polar coordinates -----------
# ## --------------------------------------------------------------
# fig, ax = plt.subplots(subplot_kw=dict(projection='polar'))
# dens_plot=np.log10(np.sum(grid3d['density'][0:3,0,:,int(grid3d['nZ']/2.),:],axis=0))
# ax.contourf(grid3d['phi_c'],grid3d['R_c'],dens_plot,cmap='jet')
# fig.tight_layout()
# ax.set_ylim([0,max(grid3d['R_c'])])
# ax.set_thetamin(50)
# ax.set_thetamax(125)

# ## --------------------------------------------------------------
# ## ------------------ plot density on polar coordinates -----------
# ## --------------------------------------------------------------
# fig, ax = plt.subplots(subplot_kw=dict(projection='polar'))
# dens_plot=np.log10(grid3d['density'][3,0,:,int(grid3d['nZ']/2.),:])
# ax.contourf(grid3d['phi_c'],grid3d['R_c'],dens_plot,cmap='plasma')
# fig.tight_layout()
# ax.set_ylim([0,max(grid3d['R_c'])])
# ax.set_thetamin(50)
# ax.set_thetamax(125)

## --------------------------------------------------------------
## -------------- plot density on Cartisian coordinates ----------
## --------------------------------------------------------------
### Now plot figures 

# fig1 = mlab.figure(size = (1024, 768), bgcolor = (1,1,1), fgcolor = (0.5, 0.5, 0.5))
# mlab.clf(fig1)
# isource = ['Q7', 'Q8']
# ray = np.array([-800., 0, 0])
# for i in isource:
#     ray_xyz = rotate_uvw(nbigeom[i]['Arot'], nbigeom[i]['Brot'], ray)/100
#     pos_xyz = nbigeom[i]['source_position']/100
#     # mlab.points3d(*pos_xyz, scale_mode = 'none', scale_factor = 1.0e-1,color = colors(0)[:3], figure = fig1)
#     mlab.plot3d([pos_xyz[0] + ray_xyz[0]/1.2, pos_xyz[0] + ray_xyz[0]],
#                 [pos_xyz[1] + ray_xyz[1]/1.2, pos_xyz[1] + ray_xyz[1]],
#                 [pos_xyz[2] + ray_xyz[2]/1.2, pos_xyz[2] + ray_xyz[2]],
#                 tube_radius = 4.0e-3, 
#                 line_width = 1.0e-2, 
#                 color = colors(i)[:3], 
#                 figure = fig1)
# mlab.points3d(xyz_los_Q7[0,]/100, xyz_los_Q7[1,]/100, xyz_los_Q7[2,]/100, 
#               scale_mode = 'none', 
#               scale_factor = 1.0e-2, 
#               color = colors(0)[:3], 
#               figure = fig1) 
# mlab.points3d(xyz_los_Q8[0,]/100, xyz_los_Q8[1,]/100, xyz_los_Q8[2,]/100, 
#               scale_mode = 'none', 
#               scale_factor = 1.0e-2, 
#               color = colors(1)[:3], 
#               figure = fig1) 
# for i in range(0, spec['nlos']):
#     mlab.plot3d([spec['los_lens'][i,0]/100, xyz_los_Q7[0, i]/100], 
#                 [spec['los_lens'][i,1]/100, xyz_los_Q7[1, i]/100], 
#                 [spec['los_lens'][i,2]/100, xyz_los_Q7[2, i]/100], 
#                 tube_radius = 1.0e-3, 
#                 line_width = 1.0e-3,
#                 opacity = 1.0, 
#                 figure = fig1)
# isurf = np.argmin(np.abs(sgrid['s_surf'] - 1.))
# xsurf = sgrid['Rsurf'][isurf,]*np.multiply(np.cos(sgrid['phi']).reshape(-1, 1), 
#                                            np.ones(len(sgrid['Rsurf'][isurf,0,])).reshape(1, -1))
# ysurf = sgrid['Rsurf'][isurf,]*np.multiply(np.sin(sgrid['phi']).reshape(-1, 1), 
#                                            np.ones(len(sgrid['Rsurf'][isurf,0,])).reshape(1, -1))
# mlab.mesh(xsurf/100, ysurf/100, sgrid['Zsurf'][isurf,]/100,
#           color = colors(2)[:3], 
#           opacity = 0.25, 
#           figure = fig1)

# dens_plot = (np.sum(grid3d['density'][0:3, 0,], axis = 0))
# dens_plot[np.isinf(dens_plot)] = np.nan
# pstp = 4
# Xc, Yc, Zc = np.empty(dens_plot.shape), np.empty(dens_plot.shape), np.empty(dens_plot.shape)
# for i in range(0, grid3d['nZ']):
#     Xc[:, i, :] = np.multiply(grid3d['R_c'].reshape((-1, 1)), np.cos(grid3d['phi_c']).reshape((1, -1)))
#     Yc[:, i, :] = np.multiply(grid3d['R_c'].reshape((-1, 1)), np.sin(grid3d['phi_c']).reshape((1, -1)))
#     Zc[:, i, :] = grid3d['Z_c'][i] * np.ones(dens_plot[:,i,:].shape)
# xplot = 1.e-2*Xc[:, ::pstp, ::pstp].reshape(-1) 
# yplot = 1.e-2*Yc[:, ::pstp, ::pstp].reshape(-1) 
# zplot = 1.e-2*Zc[:, ::pstp, ::pstp].reshape(-1)
# dplot = 1e-8*dens_plot[:, ::pstp, ::pstp].reshape(-1)
# mlab.points3d(xplot[np.isfinite(dplot)], 
#               yplot[np.isfinite(dplot)],
#               zplot[np.isfinite(dplot)],
#               dplot[np.isfinite(dplot)],
#               scale_factor = 6.e-3,
#               scale_mode = 'none',
#               colormap = 'Reds',
#               opacity = 0.3,
#               #transparent = True,
#               vmax = dplot[np.isfinite(dplot)].max(),
#               vmin = dplot[np.isfinite(dplot)].min(),
#               figure = fig3d0)

# dxyz = 1.0e-2
# nstp = 14
# intensity_sl = np.empty((spec['nlos'], nstp, nstp, nstp))
# dl = xyz_los_Q7[:,0] - spec['los_lens'][0,]
# dl /= 100
# dl = np.linalg.norm(dl, axis = 0)
# dist_arr = np.arange(dl - 0.4, dl + 0.4, 0.1)
# xyz_arr = np.empty((spec['nlos'], len(dist_arr), len(dist_arr), 3))
# dens_intp = np.empty((spec['nlos'], len(dist_arr), len(dist_arr)))
# for i in range(0, spec['nlos']):
#     for k in range(len(dist_arr)):
#         xyz_arr[i,k,] = spec['los_lens'][i,]/100 + dist_arr[k]*spec['los_vec'][i,]
#         dens_intp[i,k,] = interpn((Xc, Yc, Zc), dens_plot, xyz_arr[i, k,])

# plt.figure()
# plt.plot([0,1],[0,0],'k--')
# plt.plot(sgrid['flux_ra'],grid3d['cx_power']*1.e3,label='halo CX losses')
# plt.plot([0,1],[0,0],'k--')
# plt.xlim(0,1.)
# plt.legend(fontsize=14)
# #plt.ylim(bottom=0)
# plt.xlabel('r/a')
# plt.ylabel(r'$10^{-3}$MW/m$^3$')
# plt.tight_layout()
# plt.savefig('PLOTS/halo_cx_losses.png')

# --------------------------------------------
# -- Calculate the impurity emission ---------
# --------------------------------------------
# zimp = tables['zimps'][0]
# profiles['imp_dens'] = profiles['dene'] * \
#     (profiles['zeff'] - 1) / (zimp**2 - zimp)
# profiles['imp_dens'] *= 0
# directory= os.path.join(PyFIDASIM_ROOT,'tables/')

# impurity_intensity = impurity_cxrs_emission_ncdf(profiles, nbigeom, nbiparams, spec, grid3d, zimp=zimp,directory=directory)

# plt.figure()
# plt.plot(Rplot, np.sum(impurity_intensity[:, :, :], axis=(1, 2)) * 10, label='CVI*10')
# plt.plot(Rplot, np.sum(spec['intens'][0:2, :, :],
#                        axis=(0, 2)) * spec['dlam'], label='beam emission')
# plt.legend(fontsize=12)
# plt.xlabel('R [cm]')
# plt.ylabel(r'intensity [ph/(s sr m$^2$)]')
# plt.ylim(bottom=0)
# plt.tight_layout()
# plt.savefig('beam_emission_and_CVI_intensity_profiles.png')



# fig = plt.figure()
# ax = fig.add_subplot(111)
# xloc = np.arange(4)
# yy = np.mean(impurity_intensity[:, :, 0], axis=(0))
# width = 0.35
# rects1 = ax.bar(xloc - 0.5 * width, yy, width,
#                 error_kw=dict(elinewidth=2, ecolor='red'))
# yy = np.mean(impurity_intensity[:, :, 1], axis=(0))
# rects2 = ax.bar(xloc + 0.5 * width, yy, width,
#                 error_kw=dict(elinewidth=2, ecolor='red'))
# ax.legend((rects1[0], rects2[0]), ('n=1', 'n=2'))

# xTickMarks = ['full', 'half', 'one third', 'halo']
# ax.set_xticks(xloc)
# xtickNames = ax.set_xticklabels(xTickMarks)

# ax.set_ylabel(r'intensity [ph/(s sr m$^2$)]')
# plt.tight_layout()


# -----------------------------
# Plot Beam Emission spectra
# -----------------------------

# chR_z25 = [1, 9, 10, 18, 26, 34, 35, 43, 51, 59, 60] #z~25cm
# chR_z20 = [5, 6, 14, 22, 23, 31, 39, 48, 56, 64] #z~20cm
# comp_z25 = np.empty((len(chR_z25), 2))
# comp_z20 = np.empty((len(chR_z20), 2))

# zintp = np.linspace(10., 40., 100)
# indr = np.where(sgrid['Rsurf'][isurf, iphi,] > (sgrid['Xaxis'][iphi]**2 + sgrid['Yaxis'][iphi]**2)**0.5)[0]
# indz = np.where(np.logical_and(sgrid['Zsurf'][isurf, iphi,indr] > 0., sgrid['Zsurf'][isurf, iphi,indr] < 60.))[0]
# fintp = interp1d(sgrid['Zsurf'][isurf, iphi, indr][indz], sgrid['Rsurf'][isurf, iphi, indr][indz], kind = 'quadratic')

# ilcfs_z25 = np.argmin(np.abs(zintp - 25.))
# ilcfs_z20 = np.argmin(np.abs(zintp - 20.))

# for ich in chR_z25:
#     comp_z25[chR_z25.index(ich), 0] = np.sum(np.sum(spec['intens'][0:3, ich - 1, indl], axis = 0), axis = 0)
#     comp_z25[chR_z25.index(ich), 1] = np.sum(spec['intens'][3, ich - 1, indl])
# for ich in chR_z20:
#     comp_z20[chR_z20.index(ich), 0] = np.sum(np.sum(spec['intens'][0:3, ich - 1, indl], axis = 0), axis = 0)
#     comp_z20[chR_z20.index(ich), 1] = np.sum(spec['intens'][3, ich - 1, indl])
# plt.figure(figsize = (12, 8))
# plt.plot(Rplot[np.array(chR_z25) - 1], comp_z25[:, 0], 'o--', color = colors(1), label = r'Beam $z=25\pm0.5cm$')
# plt.plot(Rplot[np.array(chR_z20) - 1], comp_z20[:, 0], 's-.', color = colors(0), label = r'Beam $z=20\pm0.5cm$')
# plt.plot(Rplot[np.array(chR_z25) - 1], comp_z25[:, 1], '--', linewidth = 2.5, color = colors(1), label = r'Th. CX $z=25\pm0.5cm$')
# plt.plot(Rplot[np.array(chR_z20) - 1], comp_z20[:, 1], '-.', linewidth = 2.5, color = colors(0), label = r'Th. CX $z=20\pm0.5cm$')
# plt.plot([fintp(zintp)[ilcfs_z25], fintp(zintp)[ilcfs_z25]], [0, 1.8*comp_z20[-1, 0]], 'k-.', label = 'LCFS@z = 25cm')
# plt.plot([fintp(zintp)[ilcfs_z20], fintp(zintp)[ilcfs_z20]], [0, 1.8*comp_z20[-1, 0]], 'k:', label = 'LCFS@z = 20cm')
# plt.legend(loc = 'upper right', fontsize = 15, ncol = 3)
# plt.xlabel('R [cm]', fontsize = 16.5)
# plt.ylabel(r'Radiance [Ph/s/$m^2$/ster]', fontsize = 16.5)
# plt.xlim([582., fintp(zintp)[ilcfs_z20]+0.2])
# plt.minorticks_on()
# plt.ylim(bottom = 0.)#, top = np.max(comp_z25)*1.15)
# plt.title('passband 653.0-' + str(cutoff) + 'nm')

# #plt.savefig(savepath + os.sep + shot + '_' + str(t_cal) + '_beam_CX_R.png')
# # -----------------------------
# # Plot Radial density profile
# # -----------------------------
# plt.figure()
# # sum over all 6 atomic levels:
# # density_rzphi=np.sum(grid3d['density'][:,:,:,:,:],axis=1)
# density_rzphi = grid3d['density'][:, 0, :, :, :]
# # integrate over Z and phi directions
# density_r = np.zeros([4, grid3d['nR']])
# for j in range(4):
#     density_r[j, :] = np.sum(density_rzphi[j, :, :, :], axis=(
#         1, 2)) * grid3d['dZ'] * grid3d['dphi']  # *grid3d['R_c'][:]

# # plot density for the three BES components
# for j in range(4):
#     plt.plot(grid3d['R_c'], density_r[j, :], label=name[j])

# plt.legend(fontsize=14)
# plt.xlabel('R [cm]')
# plt.ylabel(r'n=1 beam density $[cm^{-3}]$')
# plt.xlim(left=500)
# plt.tight_layout()
