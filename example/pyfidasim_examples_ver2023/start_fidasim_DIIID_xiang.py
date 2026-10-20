#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Thu Mar  2 13:12:15 2023

@author: xhan
"""

# coding: utf-8

# In[21]:
import sys
# sys.path.insert(0, '../../')
import numpy as np
import matplotlib as matplotlib
import matplotlib.pyplot as plt
from pyfidasim.toolbox import plot_profiles
from pyfidasim.sgrid import interp_sgrid_array_numba
from pyfidasim.field_line_following import field_line_following,field_line_following_numba
import os
from pyfidasim.globals import PyFIDASIM_ROOT
import copy
from pyfidasim.toolbox import HiddenPrints
from pyfidasim.bremsstrahlung_along_los import bremsstrahlung
from pyfidasim.pyfidasim import calc_neutrals
colors = plt.cm.get_cmap('Dark2')


matplotlib.rcParams.update({'font.size': 24.45})
plt.close('all')
savedata = False
# memory_profiler.py -- 
# np.where() replace with fancy indexing
# manual deallocation 
# transp = {'time': 1.9, 'runid': '179854A05', 'directory': 'Data/'}
# transp = {'time': 1.5, 'runid': '190500A30', 'directory': 'Data/'}
fullpath_transp = '/Users/xhan/rzgdatashare/Scripts_Python/pyFIDASIM_gitlab/forW7X_BES/pyFIDASIM/examples/DIIID/Data/' # file downloaded from Max's branch
transp = {'time': 1.9, 'runid': '191743Z02', 'directory': fullpath_transp} 
# transp = {'time': 1.5, 'runid': '190867', 'directory': 'examples/DIIID/Data/'}
# -------------------------------
# -- FIDASIM inputs -------------
# -------------------------------
# read Equilibrium from TRANSP
from pyfidasim.TRANSP.sgrid import generate_s_grid_transp
sgrid = generate_s_grid_transp(transp,Bt_sign=1.,Ip_sign=+1.)#ntheta=50, nr=175,nz=175,#,phi_ran=[-np.pi, np.pi])

# define and plot profiles
from pyfidasim.TRANSP.profiles import read_transp_profiles
profiles = read_transp_profiles(transp, doplt=True,
                                ne_decay=0.1,te_decay=0.1,
                                ti_decay=0.1,omega_decay=0.1)

profiles['ai'] = 2.0141  # specify mass of deuterium
plot_profiles(profiles)

# read tables
from pyfidasim.cr_model import load_tables
tables = load_tables()
    
# -------------------------------
# --- NBI Setup -----------------
# -------------------------------
from pyfidasim.TRANSP.nbi_geometry import nbi_geometry_transp
nbigeom = nbi_geometry_transp(transp)

from pyfidasim.TRANSP.nbi_parameters import nbi_parameters_transp
nbiparams = nbi_parameters_transp(transp)
profiles['ai'] = 2.  # specify mass of deuterium
nbiparams['ab'] = 2.  # specify mass of deuterium
nbiparams['3']={'power':0.3,'voltage': 76.,'fraction': [0.542, 0.279, 0.179]}
nbiparams['4']={'power':0.3,'voltage': 76.,'fraction': [0.542, 0.279, 0.179]}
nbiparams['5']={'power':0.3,'voltage': 76.,'fraction': [0.542, 0.279, 0.179]}
nbiparams['6']={'power':0.3,'voltage': 76.,'fraction': [0.542, 0.279, 0.179]}
# nbiparams['7']={'power':0.3,'voltage': 76.,'fraction': [0.542, 0.279, 0.179]}
# nbiparams['8']={'power':0.3,'voltage': 76.,'fraction': [0.542, 0.279, 0.179]}
# nbiparams['9']={'power':0.3,'voltage': 76.,'fraction': [0.542, 0.279, 0.179]}
# nbiparams['10']={'power':0.3,'voltage': 76.,'fraction': [0.542, 0.279, 0.179]}

# nbigeom['3']['divergence'] =[0.,0.]
# nbiparams['source_arr'] = [2] 
nbiparams['source_arr'] = [2, 3, 4, 5] #Left
# nbiparams['source_arr'] = [6, 7, 8, 9] #Right


# Define the 3D grid used to store results
from pyfidasim.grid3d import define_grid3d
#grid3d = define_grid3d(sgrid, drz=0.2, nphi = 150, r_ran = [190,240], z_ran = [-5,5], phi_ran = [3*np.pi/2, 2*np.pi])
# grid3d = define_grid3d(sgrid)
grid3d = define_grid3d(sgrid, drz=0.1, nphi = 1500, r_ran = [190,235], z_ran = [-10,10], phi_ran = [3*np.pi/2+np.pi/8-np.pi/32, 2*np.pi-np.pi/8.-np.pi/32])
#grid3d = define_grid3d(sgrid)
# ap_dist = []
# for i in nbiparams['source_arr']:
#     source = nbigeom['sources'][i]
#     ap_dist.append(nbigeom[source]['aperture_1_distance'])

# umin=min(ap_dist)
# umax=275.+umin
# grid3d=define_grid3d(sgrid,drz=2., du=1., dvw=4., u_range=[umin,umax], v_width=90, w_width=90)
spec = {}
spec["d_lens"] = 21

# -----------------------------------
# --- Finite Fibre Optical Setup ----
# -----------------------------------
PSF_active = False #Set to False to remove finite fibre size
if PSF_active:
    d_fibre = 0.1 #1mm diameter fibres
    # p_fibre = np.array([[0.,1.5*d_fibre,0.],\
    #            [0.,0.5*d_fibre,0.],\
    #            [0.,-0.5*d_fibre,0.],\
    #            [0.,-1.5*d_fibre,0.]])
    p_fibre = np.array([[-(np.sqrt(3)/2)*d_fibre, 1.5*d_fibre,0.],[0.,d_fibre,0.], [(np.sqrt(3)/2)*d_fibre, 1.5*d_fibre,0.],\
                        [-(np.sqrt(3)/2)*d_fibre, 0.5*d_fibre,0.],[0.,0.,0.],      [(np.sqrt(3)/2)*d_fibre, 0.5*d_fibre,0.],\
                        [-(np.sqrt(3)/2)*d_fibre,-0.5*d_fibre,0.],[0.,-d_fibre,0.],[(np.sqrt(3)/2)*d_fibre,-0.5*d_fibre,0.],\
                        [-(np.sqrt(3)/2)*d_fibre,-1.5*d_fibre,0.],                 [(np.sqrt(3)/2)*d_fibre,-1.5*d_fibre,0.],\
                        ])
    npoint = 1000
    f_lens = 140
    d_lens = 21
    PSF = {    "PSFactive" : True,
               "minrun": True, # Note minrun assumes calc_density and halo is turned off
               "d_fibre" : d_fibre, 
               "p_fibre":  p_fibre,
               "npoint": npoint,
               "d_lens": d_lens
              }
else:
    PSF = None
    FFibre = None
# -----------------------------------
# ---  LINE OF SIGHT SETUP ----------
# -----------------------------------
'''NEED FOR CONE'''
from examples.DIIID.SHS_los_setup import SHS_los_setup
spec = SHS_los_setup(nbigeom, nbiparams['source_arr'],r_define=200.,dr_x_lens=210., nr = 15)
# spec = {}
spec["d_lens"] = 21
from pyfidasim.los import grid_intersections
spec = grid_intersections(spec, sgrid, grid3d) #Take out to get rid of finite Etendue

from examples.DIIID.BES_los_setup_Sam import BES_los_setup_Sam
# spec = BES_los_setup_Sam(spec, sgrid, grid3d,nbigeom, nbiparams['source_arr'], r_define =np.array([200.]))
rtemp = np.arange(219., 219. + 8*0.9, step = 0.9) #dr = 0.9 cm
ztemp = np.arange(7., 7.-8.*1.4, step = -1.4) # dz = 1.4 cm
rmesh, zmesh = np.meshgrid(rtemp, ztemp)
spec = BES_los_setup_Sam(spec, sgrid, grid3d, nbigeom, nbiparams['source_arr'], 
                         r_define = rmesh.reshape(-1), 
                         z_define = zmesh.reshape(-1))

# calculate the distance a given los intersects with a given cell.
spec['dlam'] = 0.1


# Set up spectrum routine
# from pyfidasim.toolbox import setup_trevor_spectrum
# trevor_active = True
# if trevor_active:
#     orbital_num = 3
#     spec, ncdf = setup_trevor_spectrum(orbital_num, nbiparams,spec)
# else:
#     ncdf = None
    

# if not trevor_active:
#     spec['lambda_min'] = 648.
#     spec['lambda_max'] = 664.
#     spec['wavel'] = np.arange(spec['lambda_min'], spec['lambda_max'], spec['dlam'])
#     spec['nlam'] = len(spec['wavel'])

# '''NEED FOR CONE'''
from pyfidasim.los import grid_intersections_cone, plot_cone
spec = grid_intersections_cone(spec, sgrid, grid3d,nbigeom, nbiparams['source_arr']) #Take out to get rid of finite Etendue
# plot_cone(spec, grid3d,sgrid, nbiparams, nbigeom)

# # from pyfidasim.los import grid_intersections
# # spec = grid_intersections(spec, sgrid, grid3d) #Take out to get rid of finite Etendue

# get intersection between LOS and NBI
from pyfidasim.los import nbi_intersection
R_los, Z_los,phi_los, distance = nbi_intersection(spec, nbigeom, nbiparams['source_arr'])
rpz_los = {'Rlos': R_los.reshape(rmesh.shape), 
           'Zlos': Z_los.reshape(zmesh.shape), 
           'philos': phi_los.reshape(rmesh.shape), 
           'distance': distance.reshape(rmesh.shape)}

# ----------------------------
## PLOT input geometry
# ----------------------------

# from pyfidasim.los import plot_los
# ax1, fig1=plot_los(sgrid, grid3d, spec, plot_crossed_cells=False)
from pyfidasim.toolbox import rotate_uvw
# for isource in nbiparams['source_arr']:
#     source = nbigeom['sources'][isource]
#     ray = np.array([-800.,0,0])
#     ray_xyz = rotate_uvw(nbigeom[source]['Arot'], nbigeom[source]['Brot'], ray)
#     pos_xyz = nbigeom[source]['source_position']
#     ax1.scatter([pos_xyz[0]],[pos_xyz[1]],[pos_xyz[2]],color='k')
#     ax1.plot([pos_xyz[0],pos_xyz[0]+ray_xyz[0]],[pos_xyz[1],pos_xyz[1]+ray_xyz[1]],[pos_xyz[2],pos_xyz[2]+ray_xyz[2]],color='k')
# interp = spec["los_lens"][0]+spec["los_vec"][0]*distance[0]
# ax1.scatter3D(spec["los_beam"][0][0], spec["los_beam"][0][1], spec["los_beam"][0][2])
# ax1.scatter3D(R_los[0]*np.cos(phi_los[0]),R_los[0]*np.sin(phi_los[0]),Z_los[0])
# from pyfidasim.toolbox import set_aspect_equal_3d
# set_aspect_equal_3d(ax1)
# ax1.set_xlabel('X [cm]')
# ax1.set_ylabel('Y [cm]')
# ax1.set_zlabel('Z [cm]')
# from matplotlib import rcParams
# rcParams['axes.labelpad'] = 15
# ax1.view_init(40,-120) 



nbi_colors = plt.cm.get_cmap('Set2')
from mayavi import mlab
fig3d = mlab.figure(size = (1024,768),bgcolor = (1,1,1), fgcolor = (0.5, 0.5, 0.5))
for isource in nbiparams['source_arr']:
    source = nbigeom['sources'][isource]
    ray = np.array([-800.,0,0])
    ray_xyz = rotate_uvw(nbigeom[source]['Arot'], nbigeom[source]['Brot'], ray)
    pos_xyz = nbigeom[source]['source_position']
    mlab.plot3d([pos_xyz[0],pos_xyz[0]+ray_xyz[0]],[pos_xyz[1],pos_xyz[1]+ray_xyz[1]],[pos_xyz[2],pos_xyz[2]+ray_xyz[2]],
                tube_radius = 0.1, line_width = 0.1, figure = fig3d, color = nbi_colors(isource%8)[:3])

for i in range(len(R_los)):
    mlab.points3d(R_los[i]*np.cos(phi_los[i]), R_los[i]*np.sin(phi_los[i]), Z_los[i], 
                  color = colors(i%8)[:3],
                  scale_mode = 'scalar',
                  scale_factor = 1.e-0, 
                  figure = fig3d)
    mlab.plot3d([spec['los_lens'][i, 0], spec['los_lens'][i, 0] + spec['full_los_length'][i]*spec['los_vec'][i, 0]], #distance[i]
                [spec['los_lens'][i, 1], spec['los_lens'][i, 1] + spec['full_los_length'][i]*spec['los_vec'][i, 1]], 
                [spec['los_lens'][i, 2], spec['los_lens'][i, 2] + spec['full_los_length'][i]*spec['los_vec'][i, 2]], 
                tube_radius = 0.1, line_width = 0.1, figure = fig3d, color = colors(i%8)[:3])

isurf = np.argmin(np.abs(sgrid['s_surf'] - 1.))
for phi in np.arange(grid3d['phimin'] - grid3d['rotate_phi_grid'],
                      grid3d['phimax'] - grid3d['rotate_phi_grid'], 0.01):
    X = sgrid['Rsurf'][isurf,0, :] * np.cos(phi)
    Y = sgrid['Rsurf'][isurf,0, :] * np.sin(phi)
    mlab.plot3d(X, Y, sgrid['Zsurf'][isurf, 0, :], tube_radius = 1., line_width = 1., figure = fig3d, color = (1., 1., 1.), opacity = 0.3)
    # ax1.plot3D(X, Y, sgrid['Zsurf'][isurf,0, :], color='k', lw=1., alpha=0.5)
mlab.view(focalpoint = [R_los[int(spec['nlos']/2)]*np.cos(phi_los[int(spec['nlos']/2)]), 
                        R_los[int(spec['nlos']/2)]*np.sin(phi_los[int(spec['nlos']/2)]), 
                        Z_los[int(spec['nlos']/2)]])
# # ----------------------------
# # -- run FIDASIM -------------
# # ----------------------------
# from pyfidasim.pyfidasim import calc_attenuation
# grid3d,spec=calc_attenuation(profiles, nbigeom, nbiparams, spec, sgrid, grid3d,tables, \
#                                   nmarker=5000, monte_carlo=True,calc_photon_origin=True,halo=False, calc_uvw=False,\
#                                   trevor_ncdf=ncdf, PSF = PSF, calc_density=False                        
#                                   )

# # spec, ncdf = setup_trevor_spectrum(4, nbiparams,spec)
# # grid3d,spec=calc_attenuation(profiles, nbigeom, nbiparams, spec, sgrid, grid3d,tables, \
# #                                   nmarker=10000, monte_carlo=True, calc_uvw=False, trevor_ncdf=ncdf)




# isurf = np.argmin(np.abs(sgrid['s_surf'] - 1.)) #Look for last close flux surf
# ri = np.linspace(grid3d["Rmin"],grid3d["Rmax"],num = grid3d["nR"])
# zi = np.linspace(grid3d["Zmin"],grid3d["Zmax"],num = grid3d["nZ"])
# phi = np.linspace(grid3d["phimin"],grid3d["phimax"],num = grid3d["nphi"])

# photons = np.transpose(spec["photon_origin"].sum(axis=(0,1,4))) # To save per run don't sum over phi (4)
# photons= photons/np.max(photons)
# photons[photons==0] = np.nan
# fig, ax = plt.subplots()
# c = ax.pcolor(ri, zi, photons, cmap='plasma')
# ax.set_xlabel("Radial location [cm]")
# ax.set_ylabel("Vertical Location [cm]")
# ax.set_xlim([215.,225.])
# ax.set_ylim([-5,5])
# ax.set_title("2D PSF Control")
# fig.colorbar(c, ax=ax, label = "Normalised Intensity")
# ax.plot(sgrid['Rsurf'][isurf,0,:],sgrid['Zsurf'][isurf,0,:],color='r')
# ltof_line_r = [sgrid['Rsurf'][isurf,0,-1],sgrid['Rsurf'][isurf,0,0]]
# ltof_line_z = [sgrid['Zsurf'][isurf,0,-1],sgrid['Zsurf'][isurf,0,0]]
# ax.plot(ltof_line_r,ltof_line_z,color='r')
# ax.plot(sgrid['Rsurf'][isurf-2,0,:],sgrid['Zsurf'][isurf-2,0,:],color='r')
# ltof_line_r = [sgrid['Rsurf'][isurf-2,0,-1],sgrid['Rsurf'][isurf-2,0,0]]
# ltof_line_z = [sgrid['Zsurf'][isurf-2,0,-1],sgrid['Zsurf'][isurf-2,0,0]]
# ax.plot(ltof_line_r,ltof_line_z,color='r')
# ax.plot(sgrid['Rsurf'][isurf-4,0,:],sgrid['Zsurf'][isurf-4,0,:],color='r')
# ltof_line_r = [sgrid['Rsurf'][isurf-4,0,-1],sgrid['Rsurf'][isurf-4,0,0]]
# ltof_line_z = [sgrid['Zsurf'][isurf-4,0,-1],sgrid['Zsurf'][isurf-4,0,0]]
# ax.plot(ltof_line_r,ltof_line_z,color='r')

if savedata:
    import pyfidasim.hdf5 as h  
    savepath = '/Users/xhan/rzgdatashare/BESatUW/BESdesign /DIIID_BES_PitchAngle/%s_%ss'%(transp['runid'], str(transp['time']))
    
    h.save_dict(spec, savepath + '_spec.hdf5')
    h.save_dict(sgrid, savepath + '_sgrid.hdf5')
    h.save_dict(grid3d, savepath + '_grid3d.hdf5')
    h.save_dict(nbiparams, savepath + '_nbiparams.hdf5')
    h.save_dict(profiles, savepath + '_profiles.hdf5')
    h.save_dict(nbigeom, savepath + '_nbigeom.hdf5')
    h.save_dict(rpz_los, savepath + '_RPhiZ_los.hdf5')
    print('Save file at %s'%savepath)


# # h.save_dict(spec,"C:/UW_Projects/master_pyfidasim/Saves/APS_Saves/Control/spec.hdf5")
# # h.save_dict(sgrid,"C:/UW_Projects/master_pyfidasim/Saves/APS_Saves/Control/sgrid.hdf5")
# # h.save_dict(grid3d,"C:/UW_Projects/master_pyfidasim/Saves/APS_Saves/Control/grid3d.hdf5")
# # h.save_dict(nbiparams,"C:/UW_Projects/master_pyfidasim/Saves/APS_Saves/Control/nbiparams.hdf5")
# # h.save_dict(profiles,"C:/UW_Projects/master_pyfidasim/Saves/APS_Saves/Control/profiles.hdf5")
# # h.save_dict(nbigeom,"C:/UW_Projects/master_pyfidasim/Saves/APS_Saves/Control/nbigeom.hdf5")

    
    
# # den_arr = []
# # ratio_max_arr = []
# # ratio_sum_arr = []
# # for n in np.arange(0.5,5,0.05):
     
# #       profiles["dene"] = np.ones(len(profiles["dene"]))*n*1.e13
# #       spec, ncdf = setup_trevor_spectrum(3, nbiparams,spec)
# #       grid3d,spec=calc_attenuation(profiles, nbigeom, nbiparams, spec, sgrid, grid3d,tables, \
# #                                 nmarker=5000, monte_carlo=True, calc_uvw=False, trevor_ncdf=ncdf)
# #       alpha_spec = copy.deepcopy(spec)
# #       spec, ncdf = setup_trevor_spectrum(4, nbiparams,spec)
# #       grid3d,spec=calc_attenuation(profiles, nbigeom, nbiparams, spec, sgrid, grid3d,tables, \
# #                                 nmarker=5000, monte_carlo=True, calc_uvw=False, trevor_ncdf=ncdf)
# #       beta_spec = copy.deepcopy(spec)
# #       alpha = np.zeros(len(alpha_spec["intens"][0,0,:]))
# #       beta = np.zeros(len(beta_spec["intens"][0,0,:]))
# #       for i in range(spec["nlos"]):
# #           for j in range(3):
# #               alpha += alpha_spec['intens'][j,i,:]
# #               beta += beta_spec['intens'][j,i,:]
# #       ratio_max = np.max(beta)/np.max(alpha)
# #       ratio_sum = np.sum(beta)/np.sum(alpha)
# #       den_arr.append(n)
# #       ratio_max_arr.append(ratio_max)
# #       ratio_sum_arr.append(ratio_sum)
    
# # plt.figure()
# # plt.plot(den_arr,ratio_max_arr, label = "max")
# # plt.plot(den_arr,ratio_sum_arr, label = "sum")
# # plt.legend()
# # plt.xlabel("Electron Density (10^19/m^3)")
# # plt.ylabel("Intesity Ratio (beta/alpha)")
# # plt.savefig('PLOTS/Den_beta_alpha.png')
    

# # # -----------------------------
# # # Apply Filter and AOI calculation
# # # -----------------------------


# # spectrum_avg = np.zeros(len(spec['intens'][0,0,:]))
# # ilos = 7
# # for i in range(ilos):
# #     for j in range(3):
# #         spectrum_avg += spec['intens'][j,i,:]/1.e18
# # spectrum_avg/=ilos #to average over los
# # plt.figure()
# # plt.plot(spec['wavel'],spectrum_avg)
# # plt.xlabel('wavelength [nm]')
# # plt.ylabel("Total Spectrum"+r'$10^{18}$ph/(s sr nm m$^2$)')       
# # plt.xlim([spec['lambda_min'], spec['lambda_max']])
# # plt.ylim(bottom=0.)
# # plt.tight_layout()

# # BW = 1.5 #nm
# # wavel_c = 484 #centre wavel nm
# # Filter = np.zeros(len(spec['wavel']))
# # for i, wl in enumerate(spec['wavel']):
# #     if wl > (wavel_c-BW/2) and wl < (wavel_c+BW/2):
# #         Filter[i] = 1

# # plt.figure()
# # plt.plot(spec['wavel'],spectrum_avg*Filter)
# # plt.xlabel('wavelength [nm]')
# # plt.ylabel("Total Filtered Spectrum"+r'$10^{18}$ph/(s sr nm m$^2$)')       
# # plt.xlim([spec['lambda_min'], spec['lambda_max']])
# # plt.ylim(bottom=0.)
# # plt.tight_layout()


# # BW = 5 #nm
# # wavel_c = 486.1-BW/2 #centre wavel nm
# # d = 4*np.sqrt(2)
# # R = np.linspace(0,d,num=1000)
# # spectrum_r = np.zeros(len(R))
# # j = 0
# # for r in R:
# #     AOI = np.arctan((r/d)*np.tan(10*np.pi/180))
# #     wavel_new = wavel_c*np.sqrt(1-((1/2)*np.sin(AOI))**2)
# #     # fused silica n: https://refractiveindex.info/?shelf=main&book=SiO2&page=Malitson
# #     i = 0
# #     Filter = np.zeros(len(spec['wavel']))
# #     for wl in spec['wavel']:
# #         if wl > (wavel_new-BW/2) and wl < (wavel_new+BW/2):
# #             Filter[i] = 1
# #         i += 1
# #     spectrum_r[j] = np.sum(spectrum_avg*Filter)
# #     j += 1
# # plt.figure()
# # plt.plot(R,spectrum_r/max(spectrum_r))
# # plt.xlabel('Radial position on APD (diode length)')
# # plt.ylabel("Avg light throughput (normalised)")      
# # plt.tight_layout()


# # BW = 5 #nm
# # wavel_c = 486.1-BW/2 #centre wavel nm
# # d = 4*np.sqrt(2)
# # APD_matrix = np.zeros([8,8])
# # for x in range(8):
# #     for y in range(8):
# #         r = np.sqrt(abs((x-4)+0.5)**2+abs((y-4)+0.5)**2)
# #         AOI = np.arctan((r/d)*np.tan(10*np.pi/180))
# #         wavel_new = wavel_c*np.sqrt(1-((1/2)*np.sin(AOI))**2)
# #         # fused silica n: 1.4631 https://refractiveindex.info/?shelf=main&book=SiO2&page=Malitson
# #         i = 0
# #         Filter = np.zeros(len(spec['wavel']))
# #         for wl in spec['wavel']:
# #             if wl > (wavel_new-BW/2) and wl < (wavel_new+BW/2):
# #                 Filter[i] = 1
# #             i += 1
# #         APD_matrix[x][y] = np.sum(spectrum_avg*Filter/max(spectrum_avg))
# # fig, ax = plt.subplots()
# # cbar = plt.colorbar(ax.pcolor(APD_matrix/np.max(APD_matrix)))
# # cbar.set_label("Normalised light on APD")
# # plt.xlabel("APD number (x)")
# # plt.ylabel("APD number (y)")
# # plt.grid(linewidth = 4)



# # # -----------------------------
# # # Plot Beam Emission spectra
# # # -----------------------------
# plt.figure()
# ilos = 1
# label = ['full','half','third', 'halo']
# for j in range(3):
#     plt.plot(spec['wavel'], spec['intens'][j, ilos-1, :]/1.e18, label=label[j])
    
# # plt.figure()
# # ilos = 1
# # label = ['full','half','third', 'halo']
# # for j in range(4):
# #     plt.plot(spec['wavel'], spec['intens'][j, ilos-1, :]/1.e18, label=label[j]) 
    
# # brem_spectra = bremsstrahlung(sgrid, spec, profiles)
# # plt.plot(spec['wavel'],brem_spectra[ilos-1,:]/1.e18,label="Bremsstrahlung")

# # sgrid['n0dens']=np.ones((1,sgrid['ntheta']))
# # profiles['taup'] = 0.2
# # grid1d, grid3d, spec = calc_neutrals(profiles, spec, sgrid, grid3d, tables, nmarker=500000,Ti0 = 0.1,trevor_ncdf=ncdf)
# # plt.plot(spec['wavel'], spec['intens'][3,ilos-1,:]/1.e18,label= "Passive Emmision")


# lg=plt.legend(fontsize=14,title='FIDASIM for los#: '+str(ilos))
# lg.get_title().set_fontsize(14)
# plt.xlabel('wavelength [nm]')
# plt.ylabel(r'$10^{18}$ph/(s sr nm m$^2$)')
# plt.ylim(bottom=0.)
# plt.xlim([spec['lambda_min'], spec['lambda_max']])
# plt.tight_layout()
# plt.savefig('PLOTS/beam_emission_spectra.png')


# # isurf = np.argmin(np.abs(sgrid['s_surf'] - 1.)) #Look for last close flux surf
# # a = max(max(sgrid['Rsurf'][isurf, :, :]))-176.8097
# # ri = np.linspace(grid3d["Rmin"],grid3d["Rmax"],num = grid3d["nR"])
# # x = (ri-176.8097)/a
# # plt.figure()
# # mat = spec["photon_origin"].sum(axis=(0,2,3,4))
# # plt.xlabel("Radial location (r/a)")
# # plt.ylabel("Photon Count " + r'$10^{18}$ph/(s sr nm m$^2$)')   
# # plt.title("Radial resolution (Beam L D-alpha)")
# # for i in range(np.shape(spec["photon_origin"])[1]):
# #     plt.plot(x,mat[i][:])#, label = "R = "+str(round(R_los[i],1))+" [cm]")
# # plt.legend()
# # make these smaller to increase the resolution
  
# # generate 2 2d grids for the x & y bounds
# # from scipy import spatial
# isurf = np.argmin(np.abs(sgrid['s_surf'] - 1.)) #Look for last close flux surf
# ri = np.linspace(grid3d["Rmin"],grid3d["Rmax"],num = grid3d["nR"])
# zi = np.linspace(grid3d["Zmin"],grid3d["Zmax"],num = grid3d["nZ"])
# phi = np.linspace(grid3d["phimin"],grid3d["phimax"],num = grid3d["nphi"])
# # photons = spec["photon_origin"].sum(axis=(0)) # in grid3d r,z,phi
# # for ilos in range(np.shape(photons)[0]):
# #     photons_los = photons[ilos][:][:][:]
# #     flux_pos = np.unravel_index(np.argmax(photons_los),photons_los.shape)
# #     xyz_start = [ri[flux_pos[0]]*np.cos(phi[flux_pos[2]]),ri[flux_pos[0]]*np.sin(phi[flux_pos[2]]),zi[flux_pos[1]]]
# #     dl = np.min([grid3d["dR"],grid3d["dZ"]])/10.
# #     nstep = int(np.floor((grid3d["Rmax"]-grid3d["Rmin"])*(grid3d["phimax"]-grid3d["phimin"])/(2*dl)))
# #     Bfield_pos_arr_pos = field_line_following(xyz_start,dl,nstep,sgrid['Br'],sgrid['Bz'],sgrid['Bphi'],sgrid['rotate_phi_grid'],sgrid['dphi_sym'], \
# #                 sgrid['R'],sgrid['Rmin'],sgrid['Rmax'],sgrid['dR'],sgrid['nr'], \
# #                 sgrid['Z'],sgrid['Zmin'],sgrid['Zmax'],sgrid['dZ'],sgrid['nz'], \
# #                 sgrid['phi'],sgrid['phimin'],sgrid['phimax'],sgrid['dphi'],sgrid['nphi'])
# #     Bfield_pos_arr_neg = field_line_following(xyz_start,dl,nstep,-sgrid['Br'],-sgrid['Bz'],-sgrid['Bphi'],sgrid['rotate_phi_grid'],sgrid['dphi_sym'], \
# #                 sgrid['R'],sgrid['Rmin'],sgrid['Rmax'],sgrid['dR'],sgrid['nr'], \
# #                 sgrid['Z'],sgrid['Zmin'],sgrid['Zmax'],sgrid['dZ'],sgrid['nz'], \
# #                 sgrid['phi'],sgrid['phimin'],sgrid['phimax'],sgrid['dphi'],sgrid['nphi'])
# #     Bfield_pos_arr = np.concatenate((np.flip(Bfield_pos_arr_neg,axis=0),Bfield_pos_arr_pos),axis=0)
# #     Bfield_coord_arr = np.zeros((len(Bfield_pos_arr),3,3))
# #     #find xyz find Flux path array in xyz find binorm in 
# #     surf_pos_arr_rz = np.array([np.array(sgrid["Rsurf"]).flatten().T , np.array(sgrid["Zsurf"]).flatten().T]).T
    
# #     param = 0
# #     for i, pos in enumerate(Bfield_pos_arr):
# #         if i == 0 or (pos == Bfield_pos_arr[-1]).all():
# #             continue
# #         B = xyz_to_Bxyz_numba(pos,sgrid['Br'],sgrid['Bz'],sgrid['Bphi'],sgrid['rotate_phi_grid'],sgrid['dphi_sym'], \
# #                 sgrid['R'],sgrid['Rmin'],sgrid['Rmax'],sgrid['dR'],sgrid['nr'], \
# #                 sgrid['Z'],sgrid['Zmin'],sgrid['Zmax'],sgrid['dZ'],sgrid['nz'], \
# #                 sgrid['phi'],sgrid['phimin'],sgrid['phimax'],sgrid['dphi'],sgrid['nphi'])
# #         b_dir = B/np.linalg.norm(B)
        
# #         pos_rz = [(np.sqrt(pos[0]**2+pos[1]**2),pos[2])]
        
        
# #         for j in range(len(sgrid["Rsurf"][:][0][0])):
# #             rz_surf = np.array([sgrid["Rsurf"][:][0][j].T , sgrid["Zsurf"][:][0][j].T]).T
# #             surf_dist,surf_num = spatial.KDTree(surf_pos_arr_rz).query(pos_rz,2)
        
# #         interp_surf_dist = surf_dist[0]/(surf_dist[0]+surf_dist[1])
        
        
# #         surf1_rz = np.array([sgrid["Rsurf"][surf_num[0]][0][j].T , sgrid["Zsurf"][surf_num[0]][0][j].T]).T
# #         surf2_rz = np.array([sgrid["Rsurf"][surf_num[1]][0][j].T , sgrid["Zsurf"][surf_num[1]][0][j].T]).T
# #         d_pnts1,i_pnts1 = spatial.KDTree(surf1_rz).query(pos_rz,2)
# #         d_pnts2,i_pnts2 = spatial.KDTree(surf2_rz).query(pos_rz,2)
# #         s1pnt1 = surf1_rz(i_pnts1[0])
# #         s1pnt2 = surf1_rz(i_pnts1[1])
# #         s2pnt1 = surf2_rz(i_pnts2[0])
# #         s2pnt2 = surf2_rz(i_pnts2[1])
# #         h = d_pnts1*np.sin(np.arccos((d_pnts1[0]**2+(np.linalg.norm(s1pnt1-s1pnt2))**2-d_pnts1[1]**2)/(2*d_pnts1[0]*np.linalg.norm(s1pnt1-s1pnt2))))
# #         h2 = d_pnts2*np.sin(np.arccos((d_pnts2[0]**2+(np.linalg.norm(s2pnt1-s2pnt2))**2-d_pnts2[1]**2)/(2*d_pnts2[0]*np.linalg.norm(s1pnt1-s1pnt2))))
# #         interp_surf_dist = h/(h+h2)
# #         pnt_binorm1_rz = s1pnt1+interp_surf_dist*(s1pnt1-s2pnt1)
# #         pnt_binorm2_rz = s1pnt2+interp_surf_dist*(s1pnt2-s2pnt2)
# #         t = np.arctan2(pos[1],pos[0])
# #         pnt_binorm1_xyz = [pnt_binorm1_rz[0]*np.cos(t),pnt_binorm1_rz[0]*np.sin(t),pnt_binorm1_rz[1]]
# #         pnt_binorm2_xyz = [pnt_binorm2_rz[0]*np.cos(t),pnt_binorm2_rz[0]*np.sin(t),pnt_binorm2_rz[1]]
# #         b_rc = (pos - Bfield_pos_arr[i-1])+ (pos-Bfield_pos_arr[i+1]) + (pos - pnt_binorm1_xyz) + (pos -pnt_binorm2_xyz)       
        
        
# #         b_norm = b_rc/np.linalg.norm(b_rc)
# #         b_binorm = np.cross(b_norm,b_dir)
# #         Bfield_coord_arr[i]+=[b_dir,b_norm,b_binorm]
# #     for i, pnt in enumerate(spec["los_grid_intersection_indices"][ilos][:]):
# #             if pnt.all() == 0.: 
# #                 continue
# #             xyz_pnt = [ri[pnt[0]]*np.cos(phi[pnt[2]]),ri[pnt[0]]*np.sin(phi[pnt[2]]),zi[pnt[1]]]
# #             mindist = 1e9
# #             for j,f_line_pos in enumerate(Bfield_pos_arr):
# #                 if j == 0 or (f_line_pos == Bfield_pos_arr[-1]).all():
# #                     continue
# #                 normdist = np.dot(Bfield_coord_arr[j][1],xyz_pnt-f_line_pos)
# #                 binormdist =np.dot(Bfield_coord_arr[j][2],xyz_pnt-f_line_pos)
# #                 dist = np.sqrt(normdist**2+binormdist**2)
# #                 if dist < mindist:
# #                     mindist = dist
# #             param += photons_los[pnt[0]][pnt[1]][pnt[2]]*mindist
# #     print(param)

    
        
        
# #    for iphi in phi:
# #        Br = interp_sgrid_array_numba([r], [z], [p], sgrid["Br"], \
# #                         sgrid["R"],sgrid["Rmin"],sgrid["dR"],sgrid["nr"], \
# #                         sgrid["Z"],sgrid["Zmin"],sgrid["dZ"],sgrid["nz"], \
# #                         sgrid["phi"],sgrid["phimin"],sgrid["dphi"],sgrid["nphi"])[0]
# #        Bz = interp_sgrid_array_numba([r], [z], [p], sgrid["Bz"], \
# #                         sgrid["R"],sgrid["Rmin"],sgrid["dR"],sgrid["nr"], \
# #                         sgrid["Z"],sgrid["Zmin"],sgrid["dZ"],sgrid["nz"], \
# #                         sgrid["phi"],sgrid["phimin"],sgrid["dphi"],sgrid["nphi"])[0]
# #        Bphi = interp_sgrid_array_numba([r], [z], [p], sgrid["Bphi"], \
# #                         sgrid["R"],sgrid["Rmin"],sgrid["dR"],sgrid["nr"], \
# #                         sgrid["Z"],sgrid["Zmin"],sgrid["dZ"],sgrid["nz"], \
# #                         sgrid["phi"],sgrid["phimin"],sgrid["dphi"],sgrid["nphi"])[0]
# #        b_norm = [Br,Bz,Bphi]/np.sqrt(Br**2+Bz**2+Bphi**2)
# #        rflux_norm = [r,z,0]/np.sqrt(r**2+z**2)
# #        binorm = np.cross(np.array(rflux_norm),np.array(b_norm))
# #        for i, pnt in enumerate(spec["los_grid_intersection_indices"][ilos][:]):
# #            if pnt.all() == 0.: 
# #                continue
# #            dist = np.dot(binorm,pnt-flux_pos) # could also inclue r_dist for good flux tube aligned values 
# #            param += photons_los[pnt[0]][pnt[1]][pnt[2]]*np.abs(dist)
#        # r += dr (for next phi pos) until reaches PHIMAX then 
    
# #    print(param)
# #    photons_flux= []#np.zeros(grid3d["nR"],grid3d["nZ"],grid3d["nphi"],4)
    
    
# #    for i, r in enumerate(ri):
# #        for j, z in enumerate(zi):
# #            for k, p in enumerate(phi):
# #                Br = interp_sgrid_array_numba([r], [z], [p], sgrid["Br"], \
# #                                 sgrid["R"],sgrid["Rmin"],sgrid["dR"],sgrid["nr"], \
# #                                 sgrid["Z"],sgrid["Zmin"],sgrid["dZ"],sgrid["nz"], \
# #                                 sgrid["phi"],sgrid["phimin"],sgrid["dphi"],sgrid["nphi"])[0]
# #                Bz = interp_sgrid_array_numba([r], [z], [p], sgrid["Bz"], \
# #                                 sgrid["R"],sgrid["Rmin"],sgrid["dR"],sgrid["nr"], \
# #                                 sgrid["Z"],sgrid["Zmin"],sgrid["dZ"],sgrid["nz"], \
# #                                 sgrid["phi"],sgrid["phimin"],sgrid["dphi"],sgrid["nphi"])[0]
# #                Bphi = interp_sgrid_array_numba([r], [z], [p], sgrid["Bphi"], \
# #                                 sgrid["R"],sgrid["Rmin"],sgrid["dR"],sgrid["nr"], \
# #                                 sgrid["Z"],sgrid["Zmin"],sgrid["dZ"],sgrid["nz"], \
# #                                 sgrid["phi"],sgrid["phimin"],sgrid["dphi"],sgrid["nphi"])[0]
# #                dist_kp = 
# #                dist_ky = 
# #                dist_kr = 
# #                b_norm = [Br,Bz,Bphi]/np.sqrt(Br**2+Bz**2+Bphi**2)
# #                rflux_norm = [r,z,0]/np.sqrt(r**2+z**2)
# #                binorm = np.cross(np.array(rflux_norm),np.array(b_norm))
# #                photons_flux.append([np.dot(np.array([Br,Bz,Bphi]),np.array(rflux_norm)),\
# #                                        np.dot(np.array([Br,Bz,Bphi]),np.array(binorm)),\
# #                                        np.dot(np.array([Br,Bz,Bphi]),np.array(b_norm)),\
# #                                        photons[i][j][k]])
# #plt.scatter(photons_flux[0],photons_flux[3])
    
    


# # x and y are bounds, so z should be the value *inside* those bounds.
# # Therefore, remove the last value from the z array.
# photons = np.transpose(spec["photon_origin"].sum(axis=(0,1,4)))
# fig, ax = plt.subplots()
# photons = photons/np.max(photons)
# photons[photons==0] = np.nan
# c = ax.pcolor(ri, zi, photons, cmap='plasma')
# ax.set_xlabel("Radial location [cm]")
# ax.set_ylabel("Vertical Location [cm]")
# # ax.set_xlim([ri.min(),ri.max()])
# # ax.set_ylim([zi.min(),zi.max()])
# ax.set_xlim([210.,220.])
# ax.set_ylim([-5,5])
# ax.set_title("2D PSF (Beam L D-alpha)")
# fig.colorbar(c, ax=ax, label = "Photon Count "+ r'$10^{18}$ph/(s sr nm m$^2$)')
# ax.plot(sgrid['Rsurf'][isurf-5,0,:],sgrid['Zsurf'][isurf-5,0,:],color='r')
# ltof_line_r = [sgrid['Rsurf'][isurf-5,0,-1],sgrid['Rsurf'][isurf-5,0,0]]
# ltof_line_z = [sgrid['Zsurf'][isurf-5,0,-1],sgrid['Zsurf'][isurf-5,0,0]]
# ax.plot(ltof_line_r,ltof_line_z,color='r')
# ax.plot(sgrid['Rsurf'][isurf-10,0,:],sgrid['Zsurf'][isurf-10,0,:],color='r')
# ltof_line_r = [sgrid['Rsurf'][isurf-10,0,-1],sgrid['Rsurf'][isurf-10,0,0]]
# ltof_line_z = [sgrid['Zsurf'][isurf-10,0,-1],sgrid['Zsurf'][isurf-10,0,0]]
# ax.plot(ltof_line_r,ltof_line_z,color='r')
# ax.plot(sgrid['Rsurf'][isurf-15,0,:],sgrid['Zsurf'][isurf-15,0,:],color='r')
# ltof_line_r = [sgrid['Rsurf'][isurf-15,0,-1],sgrid['Rsurf'][isurf-15,0,0]]
# ltof_line_z = [sgrid['Zsurf'][isurf-15,0,-1],sgrid['Zsurf'][isurf-15,0,0]]
# ax.plot(ltof_line_r,ltof_line_z,color='r')
# # fig, ax = plt.subplots()
# # plt.colorbar(ax.pcolor(np.transpose(np.sum(np.sum(spec["photon_origin"][:][1][:][:][:], axis = 0), axis =2))))

# # a = max(max(sgrid['Rsurf'][isurf, :, :]))-176.8097
# # x = (R_los[:-3]-176.8097)/a
# # plt.figure()
# # x_brem = []
# # for i in range(12):
# #     x_brem.append(np.mean(brem_spectra[i,:])*3.5)[:-3]
    
# # tot_light = spec["photon_origin"].sum(axis=(0,2,3,4))
# # plt.xlabel("Radial location (r/a)")
# # plt.ylabel("Signal/Bremm [ratio]")   
# # plt.plot(x,tot_light/x_brem)#, label = "R = "+str(round(R_los[i],1))+" [cm]")
# # plt.legend()

# #
# # #import pyfidasim.hdf5 as h
# # specb = h.load_dict("C:/Users/Lance Henning/Desktop/SavefileBeamLD_alpha_wide/spec.hdf5")
# # sgridb = h.load_dict("C:/Users/Lance Henning/Desktop/SavefileBeamLD_alpha_wide/sgrid.hdf5")
# # grid3db = h.load_dict("C:/Users/Lance Henning/Desktop/SavefileBeamLD_alpha_wide/grid3d.hdf5")
# # nbiparamsb = h.load_dict("C:/Users/Lance Henning/Desktop/SavefileBeamLD_alpha_wide/nbiparams.hdf5")
# # nbigeomb = h.load_dict("C:/Users/Lance Henning/Desktop/SavefileBeamLD_alpha_wide/nbigeom.hdf5")
# # profilesb = h.load_dict("C:/Users/Lance Henning/Desktop/SavefileBeamLD_alpha_wide/profiles.hdf5")
# #spec = h.load_dict("C:/Users/Lance Henning/Desktop/SavefileBeamLD_beta_wide/spec.hdf5")
# #sgrid = h.load_dict("C:/Users/Lance Henning/Desktop/SavefileBeamLD_beta_wide/sgrid.hdf5")
# #grid3d = h.load_dict("C:/Users/Lance Henning/Desktop/SavefileBeamLD_beta_wide/grid3d.hdf5")
# #nbiparams = h.load_dict("C:/Users/Lance Henning/Desktop/SavefileBeamLD_beta_wide/nbiparams.hdf5")
# #nbigeom = h.load_dict("C:/Users/Lance Henning/Desktop/SavefileBeamLD_beta_wide/nbigeom.hdf5")
# #profiles = h.load_dict("C:/Users/Lance Henning/Desktop/SavefileBeamLD_beta_wide/profiles.hdf5")
# ri = np.linspace(grid3d["Rmin"],grid3d["Rmax"],num = grid3d["nR"])
# isurf = np.argmin(np.abs(sgrid['s_surf'] - 1.)) #Look for last close flux surf
# a = max(max(sgrid['Rsurf'][isurf, :, :]))-176.8097
# x = (ri-176.8097)/a
# plt.figure()
# mat = spec["photon_origin"].sum(axis=(0,3,4))
# FWHM_x = []
# FWHM = []
# for i in range(np.shape(spec["photon_origin"])[1]):
#     FWHM_x.append(x[np.argmax(mat[i][:])])
#     matdiff = mat[i][:]-(np.max(mat[i][:])/2.)
#     zero_crossings = np.where(np.diff(np.sign(matdiff)))[0]
#     x0_0 = ri[zero_crossings[0]]
#     x1_0 = ri[zero_crossings[0]+1]
#     y0_0 = matdiff[zero_crossings[0]]
#     y1_0 = matdiff[zero_crossings[0]+1]
#     xval_0 = x0_0-y0_0*(x1_0-x0_0)/(y1_0-y0_0)
#     x0_1 = ri[zero_crossings[1]]
#     x1_1 = ri[zero_crossings[1]+1]
#     y0_1 = matdiff[zero_crossings[1]]
#     y1_1 = matdiff[zero_crossings[1]+1]
#     xval_1 = x0_1-y0_1*(x1_1-x0_1)/(y1_1-y0_1)
#     FWHM.append(xval_1-xval_0)
# FWHM_x = FWHM_x[0:2]+FWHM_x[3:]
# FWHM = FWHM[0:2]+FWHM[3:]
# plt.plot(FWHM_x,FWHM, label = "CXI",color = "tab:blue")
# plt.xlabel("Radial location (r/a)")
# plt.ylabel("Resolution FWHM [cm]")
# plt.axhline((3*0.1),label = "Fibre (CXI)", linestyle = "--",color = "tab:blue")
# plt.title("Radial resolution FWHM (Beam L)")
# plt.legend()
# #plt.axhline((3*(1+np.sqrt(3))*0.1),label = "Fibre (alpha)",linestyle= "--", color = "tab:blue")
# # mat = spec["photon_origin"].sum(axis=(0,3,4))
# # FWHM_x = []
# # FWHM = []
# # for i in range(np.shape(spec["photon_origin"])[1]):
# #     FWHM_x.append(x[np.argmax(mat[i][:])])
# #     matdiff = mat[i][:]-(np.max(mat[i][:])/2.)
# #     zero_crossings = np.where(np.diff(np.sign(matdiff)))[0]
# #     x0_0 = ri[zero_crossings[0]]
# #     x1_0 = ri[zero_crossings[0]+1]
# #     y0_0 = matdiff[zero_crossings[0]]
# #     y1_0 = matdiff[zero_crossings[0]+1]
# #     xval_0 = x0_0-y0_0*(x1_0-x0_0)/(y1_0-y0_0)
# #     x0_1 = ri[zero_crossings[1]]
# #     x1_1 = ri[zero_crossings[1]+1]
# #     y0_1 = matdiff[zero_crossings[1]]
# #     y1_1 = matdiff[zero_crossings[1]+1]
# #     xval_1 = x0_1-y0_1*(x1_1-x0_1)/(y1_1-y0_1)
# #     FWHM.append(xval_1-xval_0)
# # FWHM_x = FWHM_x[0:2]+FWHM_x[3:]
# # FWHM = FWHM[0:2]+FWHM[3:]
# # plt.plot(FWHM_x,FWHM, label = "D-alpha", color = "tab:orange")
# # plt.xlabel("Radial location (r/a)")
# # plt.ylabel("Resolution FWHM [cm]")
# # #plt.axhline((3*0.1),label = "Fibre (beta)", linestyle = "--", color = "tab:orange")
# # plt.axhline((3*(1+np.sqrt(3))*0.1),label = "Fibre (alpha)", linestyle = "--", color = "tab:orange")
# # plt.ylim([0.0,3.0])
# # plt.title("Radial resolution FWHM (Beam L)")
# # plt.legend()
# # import pyfidasim.hdf5 as h  
# # h.save_dict(spec,"C:/UW_Projects/master_pyfidasim/Saves/PSF_full4/spec.hdf5")
# # h.save_dict(sgrid,"C:/UW_Projects/master_pyfidasim/Saves/PSF_full4/sgrid.hdf5")
# # h.save_dict(grid3d,"C:/UW_Projects/master_pyfidasim/Saves/PSF_full4/grid3d.hdf5")
# # h.save_dict(nbiparams,"C:/UW_Projects/master_pyfidasim/Saves/PSF_full4/nbiparams.hdf5")
# # h.save_dict(nbigeom,"C:/UW_Projects/master_pyfidasim/Saves/PSF_full4/nbigeom.hdf5")
# # h.save_dict(profiles,"C:/UW_Projects/master_pyfidasim/Saves/PSF_full2/profiles.hdf5")
# # # # # # -----------------------------
# # # # # # Plot Neutral Spectra
# # # # # # -----------------------------
# # plt.figure()
# # plt.plot(spec['wavel'], spec['intens'][0,ilos-1,:],label= "Passive Emmision")
# # lg=plt.legend(fontsize=14,title='FIDASIM for los#: '+str(ilos))
# # lg.get_title().set_fontsize(14)
# # plt.xlabel('wavelength [nm]')
# # plt.ylabel(r'$10^{18}$ph/(s sr nm m$^2$)')
# # plt.ylim(bottom=0.)
# # plt.xlim([spec['lambda_min'], spec['lambda_max']])
# # plt.tight_layout()
# # plt.savefig('PLOTS/beam_emission_spectra.png')

# # # # ## --------------------------------------------------------------
# # # # ## ------------------ plot density on polar coordinates -----------
# # # # ## --------------------------------------------------------------
# # fig, ax = plt.subplots(subplot_kw=dict(projection='polar'))
# # ## plot sum of first three energy components
# # dens_plot=np.log10(np.sum(grid3d['density'][0:3,0,:,int(grid3d['nZ']/2.),:],axis=0))
# # ax.contourf(grid3d['phi_c'],grid3d['R_c'],dens_plot,cmap='jet')
# # ## plot halo density
# # dens_plot=np.log10(grid3d['density'][3,0,:,int(grid3d['nZ']/2.),:])
# # ax.contourf(grid3d['phi_c'],grid3d['R_c'],dens_plot,cmap='plasma')
# # ax.set_ylim([0,max(grid3d['R_c'])])
# # fig.tight_layout()


# # # -----------------------------
# # # Plot 3D neutral density
# # # -----------------------------
# # dens = np.log10(np.sum(grid3d['density'], axis=(0,1,4)))
# # n0max =  np.round(np.max(dens[np.isfinite(dens)]))
# # n0min =  np.round(np.min(dens[np.isfinite(dens)]))
# # c_levels = np.linspace(n0min, n0max, 21, endpoint=True)
# # print('nphi ouput:', grid3d['nphi'])



# # ## plot the neutral density   
# # iphi= 0
# # fig = plt.figure()
# # ax = fig.add_subplot(111)

# # ## plot FIDASIM result
# # cm=ax.contourf(grid3d['R_c'], grid3d['Z_c'], np.transpose(dens[:, :]), cmap='plasma', levels=c_levels)
# # cax = plt.colorbar(cm)
# # cax.set_label(r'$log(n_{0})$')

# # ''' 
# # ## plot EMC3-EIRENE
# # cm = ax.contourf(rmesh[iphi_emc3,:,:],zmesh[iphi_emc3,:,:],np.log10(n0[iphi_emc3,:,:]),cmap='gray')
# # ax.scatter(rmesh[iphi_emc3,0,:],zmesh[iphi_emc3,0,:],c=np.log10(n0[iphi_emc3,0,:]),cmap='jet')        
# # cax = plt.colorbar(cm)
# # cax.set_label(r'$log(n_{0})$')
# # #ax.set_title(str(np.round(np.rad2deg(phi),1)))
# # '''
# # ## plot the VMEC separatrix
# # isurf = np.argmin(np.abs(sgrid['s_surf'] - 1.))
# # ax.plot(sgrid['Rsurf'][isurf,iphi,:],sgrid['Zsurf'][isurf,iphi,:],color='k',linestyle='--')
# # ax.scatter(sgrid['Rsurf'][isurf,iphi,:],sgrid['Zsurf'][isurf,iphi,:],c=np.log10(sgrid['n0dens'][iphi,:]),cmap='jet')
# # ax.set_xlabel('R [cm]')
# # ax.set_ylabel('Z [cm]')
# # ax.set_aspect('equal')
# # fig.tight_layout() 

