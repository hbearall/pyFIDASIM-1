import numpy as np
from pyfidasim.cr_model import load_tables
from pyfidasim.globals import PyFIDASIM_ROOT

def start_org(FIDASIM):
    '''
    FIDASIM Dictionary
    created by Aidan Edmondson ajedmondson@wisc.edu
    
    ---------------------------------------------------------------------------
    DESCRIPTION
    ---------------------------------------------------------------------------
    The following function will return the necessary inputs to run pyFIDASIM. 
    In order to do so, a dictionary containing the key names listed below along
    with their associated values will need to be supplied to the function when
    it is called.
    
    ---------------------------------------------------------------------------
    ADDITIONAL NOTES
    ---------------------------------------------------------------------------
    Some values are an optional key in the dictionary and are marked with
    [OPTIONAL] beside the name. There may also be a value next to the tag such
    [OPTIONAL-x] where x represents the default value for the key if a value is
    not supplied.
    
    The keys are also organized into subcategories for ease of access.
    
    For W7-X users, please skip the "Spectrometer Data" section except for the 
    following keys: 'dlam', 'lambda_min', and 'lambda_max'. There is a
    dedicated scipt for importing W7-X line of sight data.
    
    ---------------------------------------------------------------------------
    KEY NAMES
    ---------------------------------------------------------------------------
    
    Spectrometer Data
    -----------------
    los_pos: 2D N x 3 array
        row is x,y,z positions in cm relative to to the fusion device center
        each row represents a single spectrometer line-of-sight origin point
    
    los_vec: 2D N x 3 array
        row is x,y,z vectors in cm relative to to the fusion device center
        each row represents a single spectrometer line-of-sight vector
        
    los_name [OPTIONAL]: 1D N-size list
        each value represents the name of a spectrometer in corresponding order
        with los_vec and los_pos
        
    calc_stark_split [Optional-True]: Boolean value (True or False)
        if set to True, calculated spectra will include stark splitting
        
    only_pi [OPTIONAL-False]: Boolean value (True or False)
        if set to True, will only include the pi polarized light for spectra
        
    dlam: Float or Int
        the resolution in nm of the spectra calculated by pyFIDASIM
        
    lambda_min: Flaot or Int
        the minimum value in nm for the wavelength range used to store spectra 
        values
        
    lambda_max: Float or Int
        the maximum value in nm for the wavelength range used to store spectra 
        values
        
    multi_spec [OPTIONAL-False]: Boolean (True or False)
        enables the user to specify transition lines other than Balmer-Alpha
        to be simulated for the neutral beam emission spectra; if specified,
        the lambda_min and lambda_max become optional
    
    transition: List of two Ints
        the first int is the the max orbital number that will transition down 
        to the second int representing the smaller orbital number. can use max 
        orbital number of 6, 5, 4, and 3, where the second orbital number must 
        be smaller than the max orbital number
        
        
    Impurity Data
    -------------    
    impurities [OPTIONAL-['Carbon']]: List of N Strings
        list of impurities in the plasma from the following options
        ['Argon','Boron','Carbon','Neon','Nitrogen','Oxygen']
    
    path_to_tables [OPTIONAL]: String
        sets a custom path to load tables used for impurity calculations
        but will by default load from existing tables
    
    load_raw_data [OPTIONAL-True]: Boolean (True or False)
        if true, will load raw data from pre-supplied tables, if false, will
        load the data from fidasim_tables.hdf5
        
        
    Grid Information
    ----------------
    grid_drz [OPTIONAL-2.]: Float or Int
        the precision of the grid used by pyFIDASIM for storing density,
        calculating intersections, and other relevant information
        
    u_range [OPTIONAL]: List of two Floats or Ints
        this option is for users wishing to store density information along a
        beam-aligned grid; must be defined in order to store beam-aligned
        density values
        
    du [OPTIONAL-1.]: Float
        the steplength in centimeters along the beam-direction to store density
        information (defines the precision in the beam-aligned direction)
        
    dvw [OPTIONAL-1.]: Float
        the steplength in centimeters along the axes prependicular to the beam
        path (defines the precision in the directions perpendicular to the beam
        path)
        
    v_width [OPTIONAL-5.] Float or Int
        the total length of the v-axis over which to store beam-aligned density
        values; should be set large enough to encompass the entire beams extent
        along that axis
        
    v_width [OPTIONAL-5.] Float or Int
        the total length of the w-axis over which to store beam-aligned density
        values; should be set large enough to encompass the entire beams extent
        along that axis
    
        
    Other
    -----
    ion_mass: Float or Int
        the mass number of the primary ion type in the plasma 
        (eg ~1 for protium)
        
    nbi_mass: Float or Int
        the mass number of the primary ion type injected by the neutral beam
        (eg ~1 for protium)
        
        
    TRANSP Files
    For users with TRANSP files the following keys should be used
    ---------------------------------------------------------------------------
    transp [OPTIONAL-False]: Boolean value (True or False)
        if set to true, will use the TRANSP routines which is necessary for
        those with data from TRANSP files
        
    time: Float or Int
        the time point in the TRANSP run to take information from
        
    runid: String
        run id for the desired TRANSP run
        
    directory: String
        location of TRANSP files relative to your code location; the cdf and 
        dat file from TRANSP are necessary for setup
        
    ntheta [OPTIONAL-200]: Int
        the amount of theta divisions used to store the magnetic field, the 
        higher the value the more precise the spatial magnetic field
    
    nr [OPTIONAL-300]: Int
        the amount of r domain divisions used to store the magnetic field, the 
        higher the value the more precise the spatial magnetic field
    
    nz [OPTIONAL-300]: Int
        the amount of z domain divisions used to store the magnetic field, the 
        higher the value the more precise the spatial magnetic field
        
    phi_ran [OPTIONAL]: List of two radian Float values
        the phi range over which the equilibria is taken; if not specified, 
        will apply over the whole 0 to 2pi range
        
    Bt_sign [OPTIONAL-1]: 1 or -1
        the direction of the toroidal magnetic field
        
    Ip_sign [OPTIONAL-1]: 1 or -1
        the direction of the plasma current
    
    prof_plot [OPTIONAL-False]: Boolean (True or False)
        if set to True, will plot the plasma profiles
    
    s_new [OPTIONAL]: List of floats
        the new s-domain over which to define the plasma profiles
    
    n_decay [OPTIONAL-0.1]: Float
        the decay length from the s-domain which defines the rate of the ion 
        and electron density decay in the scrape-off layer (s>1.0)
    
    te_decay [OPTIONAL-0.1]: Float
        the decay length from the s-domain which defines the rate of the 
        electron temperature decay in the scrape-off layer (s>1.0)    
    
    ti_decay [OPTIONAL-0.1]: Float
        the decay length from the s-domain which defines the rate of the ion
        temperature decay in the scrape-off layer (s>1.0)    
    
    omega_decay [OPTIONAL-0.1]: Float  ###NEEDS BETTER DEFINITION (omega?)
        the decay length from the s-domain which defines the rate of the omega
        decay in the scrape-off layer (s>1.0)    
    
    nbi_plot [OPTIONAL-False]: Boolean (True or False)
        plots the neutral beam information as a function of time    
    
    
    Device Specific Keys
    Ignore keys not related to the target device
    
    W7-X
    ---------------------------------------------------------------------------
    machine: String
        if running pyFIDASIM for W7-X, this key must be set to "W7X"    
    
    los_shot [OPTIONAL]: String
        the shot ID used to load line of sight data; if not set, will load from
        the default '20180823.035'
    
    los_head [OPTIONAL-'AEA']: String
        subset of line of sights to use in simulation
        (eg 'AEA', 'AE', 'AEM', 'AET')
        
    los_file [OPTIONAL]: String
        if specified, will load line of sight information from the given file
        rather than the pre-supplied file
        
    los_default [OPTIONAL-False]: Boolean
        if set to True, will use fixed default line of sight parameters
    
    progID [OPTIONAL]: String
        the desired investiagted discharge number, if not specified, will load
        the standard config from discharge '20180823.037'
        
    vmecID [OPTIONAL]: String
        the VMEC ID to load the "wout" file from; if progID is specified, it 
        will override this key
    
    eq_path [OPTIONAL]: String
        the path to the desired "wout" file; if progID or vemcID is specified, 
        they will override this key
        
    extended_vmec_factor [OPTIONAL-1.0]: Float or Int
        this key will extended the vmec file to a larger s-coordinate domain
        
    b0_factor [OPTIONAL-1.0]: Float or Int
        scaling factor for the magnetic field
    
    drz [OPTIONAL-2.0]: Float or Int
        precision of the r and z domains for the magnetic field
        
    phi_ran [OPTIONAL]: List of two radian Float values
        the phi range over which the equilibria is taken; if not specified, 
        will apply over the whole 0 to 2pi range
        
    prof_path [OPTIONAL]: String
        the path to an hdf5 to load profile information; if not specified, will
        load from 'Data/W7Xprofiles.h5'
    
    shot_num [OPTIONAL]: String
        the shot number for nbi information; by default will use '20180920.042'
    
    t_start [OPTIONAL-6.5]: Float
        start time of the NBI operation window
    
    t_stop [OPTIONAL-6.52]: Float
        end time of NBI operation window
        
    nbi_cur_frac [OPTIONAL]: List of Floats
        manually set neutral beam current fractions; if not set, will read the
        beam fractions using the shot number
    
    nbi_debug [OPTIONAL-False]: Boolean (True or False)
        if set to True, will plot NBI information for debugging
        
    nbi_default [OPTIONAL-False]: Boolean (True or False)
        if set to True, will use fixed default NBI parameters

    
    Skip Option
    -----------
    skip [OPTIONAL]: List of N-Strings
        for advanced users, can specify to skip the creation process for some
        of the return values (these values will not be returned); need to 
        specify from the following list ['spec','tables','sgrid','profiles',
                                         'nbigeom','nbiparams','grid3d']
        if sgrid is skipped, grid3d will be skipped as well
    
    ---------------------------------------------------------------------------
    RETURNS
    ---------------------------------------------------------------------------
    returns: spec, tables, sgrid, profiles, nbigeom, nbiparams, grid3d
    
    for multi_spec users:
    returns: spec, tables, sgrid, profiles, nbigeom, nbiparams, grid3d, ncdf
    
    ---------------------------------------------------------------------------
    To-Do
    ---------------------------------------------------------------------------
    -Update sgrid for new features being added
    
    '''          
    
    spec,tables,sgrid,profiles,nbigeom,nbiparams,grid3d = np.ones(7)
    if "skip" in FIDASIM.keys():
        if 'spec' in FIDASIM['skip']:
            spec=None
        if 'tables' in FIDASIM['skip']:
            tables=None
        if 'sgrid' in FIDASIM['skip']:
            sgrid=None
            grid3d=None
        if 'profiles' in FIDASIM['skip']:
            profiles=None
        if 'nbigeom' in FIDASIM['skip']:
            nbigeom=None
        if 'nbiparams' in FIDASIM['skip']:
            nbiparams=None
        if 'grid3d' in FIDASIM['skip']:
            grid3d=None
    ncdf=None
    
    
    if spec is not None:
        if "machine" in FIDASIM.keys():
            if FIDASIM["machine"] == "W7X":
               spec = start_spec_W7X(FIDASIM)
            else:
                spec = start_spec(FIDASIM)
        else:
            spec = start_spec(FIDASIM)
        if "multi_spec" in FIDASIM.keys():
            if FIDASIM["multi_spec"]:
                spec, ncdf = multi_transition(FIDASIM, spec)
    if tables is not None:
        tables = start_tables(FIDASIM)
    if sgrid is not None: 
        if 'transp' in FIDASIM.keys():
            if FIDASIM['transp']:
                transp = transp_check(FIDASIM)
                sgrid = start_sgrid_transp(FIDASIM, transp)
            else:
                if "machine" not in FIDASIM.keys():
                    raise Exception("The key machine or transp must be" +\
                                    " defined")
                sgrid = start_sgrid_machine(FIDASIM)
        else:
            if "machine" not in FIDASIM.keys():
                raise Exception("The key machine or transp must be" +\
                                " defined")
            sgrid = start_sgrid_machine(FIDASIM)
    if profiles is not None: 
        if 'transp' in FIDASIM.keys():
            if FIDASIM['transp']:
                transp = transp_check(FIDASIM)
                profiles = start_profiles_transp(FIDASIM, transp)
            else:
                if "machine" not in FIDASIM.keys():
                    raise Exception("The key machine or transp must be" +\
                                    " defined")
                profiles = start_profiles_machine(FIDASIM)
        else:
            if "machine" not in FIDASIM.keys():
                raise Exception("The key machine or transp must be" +\
                                " defined")
            profiles = start_profiles_machine(FIDASIM)
    if nbigeom is not None: 
        if 'transp' in FIDASIM.keys():
            if FIDASIM['transp']:
                transp = transp_check(FIDASIM)
                from pyfidasim.TRANSP.nbi_geometry import nbi_geometry_transp
                nbigeom = nbi_geometry_transp(transp)
            else:
                if "machine" not in FIDASIM.keys():
                    raise Exception("The key machine or transp must be" +\
                                    " defined")
                from pyfidasim.input_preparation.W7X.nbi_geometry \
                    import nbi_geometry
                nbigeom = nbi_geometry()
        else:
            if "machine" not in FIDASIM.keys():
                raise Exception("The key machine or transp must be" +\
                                " defined")
            from pyfidasim.input_preparation.W7X.nbi_geometry \
                import nbi_geometry
            nbigeom = nbi_geometry()
    if nbiparams is not None: 
        if 'transp' in FIDASIM.keys():
            if FIDASIM['transp']:
                transp = transp_check(FIDASIM)
                nbiparams = start_nbiparams_transp(FIDASIM, transp)
            else:
                if "machine" not in FIDASIM.keys():
                    raise Exception("The key machine or transp must be" +\
                                    " defined")
                nbiparams = start_nbiparams_machine(FIDASIM)
        else:
            if "machine" not in FIDASIM.keys():
                raise Exception("The key machine or transp must be" +\
                                " defined")
            nbiparams = start_nbiparams_machine(FIDASIM)
        if grid3d is not None:
            grid3d = start_grid3d(FIDASIM,sgrid)
        if grid3d is not None and spec is not None and sgrid is not None:
            from pyfidasim.los import grid_intersections
            spec = grid_intersections(spec, sgrid, grid3d)
    
    return [x for x in [spec,tables,sgrid,profiles,nbigeom,nbiparams,grid3d,
                        ncdf] 
            if x is not None]


#Function to implement
def variable_check(FIDASIM, value, var_type, optional=False, default_val="00"):
    if value in FIDASIM.keys():
        if not isinstance(FIDASIM[value],var_type):
            raise Exception(f"The key {value} must be of the " +\
                            "following type(s): " + str(var_type))
        else:
            return FIDASIM[value]
    elif optional and default_val != "00":
        return default_val
    else:
        raise Exception(f"The key {value} is missing from the dictionary")

def multi_transition(FIDASIM, spec):
    nbi_mass = variable_check(FIDASIM,"nbi_mass",(float,int))
    if nbi_mass == 1.0:
        beam_type = "H"
    elif nbi_mass == 2.0:
        beam_type = "D"
    else:
        raise Exception("The multi-transition only works for H or D beam, "+ 
                         "nbi_mass = 1.0 or 2.0)")
    
    if "transition" in FIDASIM.keys():  
        if isinstance(FIDASIM['transition'],list):
            transition = FIDASIM['transition']
        else:
            raise Exception("The key transition must be a list")
        if len(np.shape(transition)) != 1:
            raise Exception("The key transition does not have just 1 "+\
                            "dimension")
        elif np.shape(transition)[0] != 2:
            raise Exception("The key transition is not length 2")
        if not all(isinstance(x, (int)) for x in transition):
            raise Exception("The key transition contains elements that "+\
                            "are not int type")
        if transition[0] < transition[1]:
            raise Exception("The maximum orbital level should not be smaller" +
                            " than the minimum orbital level")
    else:
        raise Exception("The key transition is required if using multi_spec")
        
    filename = beam_type+"_n"+str(transition[0])+"_"+str(transition[1])+".ncdf"
    from pyfidasim.toolbox import read_netCDF_stark
    import os
    cdfvars,lambda0,trans,l_to_dwp = read_netCDF_stark(
        os.path.join(PyFIDASIM_ROOT,'tables/orbital_ncdf_data/'+filename))
    ncdf = {"cdfvars":cdfvars, "lambda0": lambda0, "trans": trans, 
            "l_to_dwp":l_to_dwp, "active": True}

    if "lambda_min" not in FIDASIM:
        spec["lambda_min"] = lambda0-5
    else:
        spec["lambda_min"] = FIDASIM['lambda_min']
        
    if "lambda_max" not in FIDASIM:
        spec["lambda_max"] = lambda0+5
    else:
        spec["lambda_max"] = FIDASIM['lambda_max']
       
    spec['wavel'] = np.arange(spec['lambda_min'], spec['lambda_max'], 
                              spec['dlam'])
    spec['nlam'] = len(spec['wavel'])
    
    return spec, ncdf

def transp_check(FIDASIM):
    if 'machine' in FIDASIM.keys():
            raise Exception("The Transp key must be set to false when using" +\
                            " the machine key")
    time = variable_check(FIDASIM, 'time', (float,int))
    runid = variable_check(FIDASIM, 'runid', str)
    directory = variable_check(FIDASIM, 'directory', str)

    return {'time': time, 'runid': runid, 'directory': directory}
        
def start_spec(FIDASIM):
    spec = {}
    for i in ['los_pos','los_vec']:
        if i not in FIDASIM.keys():
            raise Exception(f"The key {i} is missing from the dictionary")
    if isinstance(FIDASIM['los_pos'],list):
        spec['los_lens'] = np.array(FIDASIM['los_pos'])
    elif isinstance(FIDASIM['los_pos'],np.ndarray):
        spec['los_lens'] = FIDASIM['los_pos']
    else:
        raise Exception("The key los_pos must be a list or numpy array")
    if len(np.shape(spec['los_lens'])) != 2:
        raise Exception("The key los_pos does not have just 2 dimensions")
    elif np.shape(spec['los_lens'])[1] != 3:
        raise Exception("The key los_pos second dimension is not length 3")
    if not all(isinstance(y,(float,int)) for x in spec['los_lens'] for y in x):
        raise Exception("The key los_pos contains elements that are not "+\
                        "float or int types")
    if isinstance(FIDASIM['los_vec'],list):
        spec['los_vec'] = np.array(FIDASIM['los_vec'])
    elif isinstance(FIDASIM['los_vec'],np.ndarray):
        spec['los_vec'] = FIDASIM['los_vec']
    else:
        raise Exception("The key los_vec must be a list or numpy array")
    if len(np.shape(spec['los_vec'])) != 2:
        raise Exception("The key los_vec does not have just 2 dimensions")
    elif np.shape(spec['los_vec'])[1] != 3:
        raise Exception("The key los_vec second dimension is not length 3")
    if not all(isinstance(y, (float,int)) 
               for x in spec['los_vec'] for y in x):
        raise Exception("The key los_pos contains elements that are not "+\
                        "float or int types")
    if np.shape(spec['los_vec'])[1] != np.shape(spec['los_lens'])[1]:
        raise Exception("The keys los_pos and los_vec are not the same size")
    if "los_name" in FIDASIM.keys():
        if isinstance(FIDASIM['los_name'],list):
            spec['losname'] = FIDASIM['los_name']
        else:
            raise Exception("The key los_name must be the list type")
        if len(np.shape(spec['losname'])) != 1:
            raise Exception("The key los_name must be only 1 dimension")
        if len(spec['losname']) != np.shape(spec['los_vec'])[0]:
            raise Exception("The key los_name does not have the same length"+ \
                            " as number of rows in key los_pos and los_vec")
        if not all(isinstance(x, str) for x in spec['losname']):
            raise Exception("The key los_pos contains elements that are not "+\
                            "string type")
    else:
        spec['losname'] = \
            ["LOS " + str(x) for x in np.arange(np.shape(spec['los_vec'])[1])]
    
    spec['calc_stark_spitting']= variable_check(FIDASIM, 'calc_stark_split', 
                                                bool, optional=True,
                                                default_val=True)
    spec['only_pi']= variable_check(FIDASIM, "only_pi", bool, optional=True,
                                    default_val=False)
    
    if "multi_spec" in FIDASIM.keys():
        if not FIDASIM['multi_spec']:
            spec['dlam']= variable_check(FIDASIM, 'dlam', (float,int))
            spec['lambda_min']= variable_check(FIDASIM, 'lambda_min', 
                                               (float,int))
            spec['lambda_max']= variable_check(FIDASIM, 'lambda_max', 
                                               (float,int))    
            spec['wavel']=np.arange(spec['lambda_min'],spec['lambda_max'],
                                    spec['dlam'])
            spec['nlam']=len(spec['wavel'])
    else:
        spec['dlam']= variable_check(FIDASIM, 'dlam', (float,int))
        spec['lambda_min']= variable_check(FIDASIM, 'lambda_min', (float,int))
        spec['lambda_max']= variable_check(FIDASIM, 'lambda_max', (float,int))    
        spec['wavel']=np.arange(spec['lambda_min'],spec['lambda_max'],
                                spec['dlam'])
        spec['nlam']=len(spec['wavel'])
    
    spec['nlos']=len(spec['losname'])
    
    return spec

def start_spec_W7X(FIDASIM):
    shot = variable_check(FIDASIM,"los_shot",str,optional=True,
                          default_val='20180823.035')
    head = variable_check(FIDASIM,"los_head",str,optional=True,
                          default_val='AEA')
    file = variable_check(FIDASIM,"los_file",str,optional=True,
                          default_val='')
    default = variable_check(FIDASIM,"los_default",bool,optional=True,
                          default_val=False)
        
    from pyfidasim.input_preparation.W7X.los_geometry import los_geometry
    spec = los_geometry(shot=shot,head=head,file=file,default=default)
    
    if "multi_spec" in FIDASIM.keys():
        if not FIDASIM['multi_spec']:
            spec['dlam']= variable_check(FIDASIM, 'dlam', (float,int))
            spec['lambda_min']= variable_check(FIDASIM, 'lambda_min', 
                                               (float,int))
            spec['lambda_max']= variable_check(FIDASIM, 'lambda_max', 
                                               (float,int))    
            spec['wavel']=np.arange(spec['lambda_min'],spec['lambda_max'],
                                    spec['dlam'])
            spec['nlam']=len(spec['wavel'])
    else:
        spec['dlam']= variable_check(FIDASIM, 'dlam', (float,int))
        spec['lambda_min']= variable_check(FIDASIM, 'lambda_min', (float,int))
        spec['lambda_max']= variable_check(FIDASIM, 'lambda_max', (float,int))    
        spec['wavel']=np.arange(spec['lambda_min'],spec['lambda_max'],
                                spec['dlam'])
        spec['nlam']=len(spec['wavel'])
    
    return spec

def start_tables(FIDASIM):
    
    if "impurities" in FIDASIM.keys():
        if isinstance(FIDASIM['impurities'],list):
            impurities = FIDASIM['impurities']
        else:
            raise Exception("The key impurities must be a list")
        if len(np.shape(impurities)) != 1:
            raise Exception("The key impurities must be 1 dimension")
        imp = ['Argon','Boron','Carbon','Neon','Nitrogen','Oxygen']
        if not all(elem in imp  for elem in impurities):
            raise Exception("The key impurities has unexpected string values")
    else:
        impurities = ['Carbon']
    
    path_to_tables = variable_check(FIDASIM,"path_to_tables",str,optional=True,
                          default_val=None)
    load_raw_data = variable_check(FIDASIM,"load_raw_data",bool,optional=True,
                          default_val=True)
    
    return load_tables(load_raw_data, path_to_tables, impurities)

def start_sgrid_transp(FIDASIM, transp):
    
    ntheta = variable_check(FIDASIM,"ntheta",int,optional=True,default_val=200)
    nr = variable_check(FIDASIM,"nr",int,optional=True,default_val=300)
    nz = variable_check(FIDASIM,"nz",int,optional=True,default_val=300)
    
    if "phi_ran" in FIDASIM.keys():  
        if isinstance(FIDASIM['phi_ran'],list):
            phi_ran = FIDASIM['phi_ran']
        else:
            raise Exception("The key phi_ran must be a list")
        if len(np.shape(phi_ran)) != 1:
            raise Exception("The key phi_ran does not have just 1 "+\
                            "dimension")
        elif np.shape(phi_ran)[0] != 2:
            raise Exception("The key phi_ran is not length 2")
        if not all(isinstance(x, (float,int)) for x in phi_ran):
            raise Exception("The key phi_ran contains elements that "+\
                            "are not float or int types")
        elif not all(x>=0 for x in phi_ran):
            phi_ran = list(np.array(phi_ran)+2*np.pi)
    else:
        phi_ran=[0., 2. * np.pi]
    if "Bt_sign" in FIDASIM.keys():
        if FIDASIM['Bt_sign'] != 1 and FIDASIM['Bt_sign'] != -1:
            Bt_sign = np.array(FIDASIM['Bt_sign'])
        else:
            raise Exception("The key Bt_sign must be of value 1 or -1")
    else:
        Bt_sign = 1.
    if "Ip_sign" in FIDASIM.keys():
        if FIDASIM['Ip_sign'] != 1 and FIDASIM['Ip_sign'] != -1:
            Ip_sign = np.array(FIDASIM['Ip_sign'])
        else:
            raise Exception("The key Ip_sign must be of value 1 or -1")
    else:
        Ip_sign = 1.
    
    from pyfidasim.TRANSP.sgrid import generate_s_grid_transp
    sgrid = generate_s_grid_transp(transp, ntheta=ntheta, nr=nr,nz=nz, 
            phi_ran=phi_ran, Bt_sign=Bt_sign, Ip_sign=Ip_sign)
            
    return sgrid

def start_sgrid_machine(FIDASIM):
    if FIDASIM['machine'] == 'W7X':
        progID = variable_check(FIDASIM,"progID",str,optional=True,
                              default_val='')
        vmecID = variable_check(FIDASIM,"vmecID",str,optional=True,
                              default_val='')
        woutpath = variable_check(FIDASIM,"eq_path",str,optional=True,
                              default_val='')
        extended_vmec_factor = variable_check(FIDASIM,"extended_vmec_factor",
                                              (float,int),optional=True,
                                              default_val=1)
        b0_factor = variable_check(FIDASIM,"b0_factor",(float,int),
                                   optional=True,default_val=1)
        drz = variable_check(FIDASIM,"drz",(float,int),
                                   optional=True,default_val=2)

        if "phi_ran" in FIDASIM.keys():  
            if isinstance(FIDASIM['phi_ran'],list):
                phi_ran = FIDASIM['phi_ran']
            else:
                raise Exception("The key phi_ran must be a list")
            if len(np.shape(phi_ran)) != 1:
                raise Exception("The key phi_ran does not have just 1 "+\
                                "dimension")
            elif np.shape(phi_ran)[0] != 2:
                raise Exception("The key phi_ran is not length 2")
            if not all(isinstance(x, (float,int)) for x in phi_ran):
                raise Exception("The key phi_ran contains elements that "+\
                                "are not float or int types")
            elif not all(x>=0 for x in phi_ran):
                phi_ran = list(np.array(phi_ran)+2*np.pi)
        else:
            phi_ran=None
        
        from pyfidasim.input_preparation.W7X.equilibrium import equilibrium
        sgrid = equilibrium(progID=progID, woutpath = woutpath, 
                vmecID = vmecID, 
                extended_vmec_factor = extended_vmec_factor, 
                b0_factor = b0_factor, drz=drz,phi_ran=phi_ran)
    else:
        raise Exception("The machine specified is not found")
        
    return sgrid

def start_profiles_transp(FIDASIM,transp):
    doplt = variable_check(FIDASIM,"prof_plot",bool,optional=True,
                           default_val=False)
    if "s_new" in FIDASIM.keys():  
        if isinstance(FIDASIM['s_new'],list):
            s_new = FIDASIM['s_new']
        else:
            raise Exception("The key s_new must be a list")
        if len(np.shape(s_new)) != 1:
            raise Exception("The key s_new does not have just 1 dimension")
        elif not all(isinstance(x, float) for x in s_new):
            raise Exception("The key s_new contains elements that "+\
                            "are not float types")
    else:
        s_new=[]
    ne_decay = variable_check(FIDASIM,"n_decay",(float,int),optional=True,
                           default_val=0.1)
    te_decay = variable_check(FIDASIM,"te_decay",(float,int),optional=True,
                           default_val=0.1)
    ti_decay = variable_check(FIDASIM,"ti_decay",(float,int),optional=True,
                           default_val=0.1)
    omega_decay=variable_check(FIDASIM,"omega_decay",(float,int),optional=True,
                           default_val=0.1)
    ion_mass = variable_check(FIDASIM,"ion_mass",(float,int))
    
    from pyfidasim.TRANSP.profiles import read_transp_profiles
    profiles = read_transp_profiles(transp, doplt=doplt,s_new=s_new, 
                                    ne_decay=ne_decay, te_decay=te_decay,
                                    ti_decay=ti_decay,omega_decay=omega_decay) 
    profiles['ai'] = ion_mass
    
    return profiles

def start_profiles_machine(FIDASIM):
    if FIDASIM['machine'] == 'W7X':
        file = variable_check(FIDASIM,"prof_path",str,optional=True,
                              default_val='Data/W7Xprofiles.h5')
    if "impurities" in FIDASIM.keys():
        if isinstance(FIDASIM['impurities'],list):
            impurities = FIDASIM['impurities']
        else:
            raise Exception("The key impurities must be a list")
        if len(np.shape(impurities)) != 1:
            raise Exception("The key impurities must be 1 dimension")
        imp = ['Argon','Boron','Carbon','Neon','Nitrogen','Oxygen']
        if not all(elem in imp  for elem in impurities):
            raise Exception("The key impurities has unexpected string values")
        zimp = [18,5,6,10,7,8]
        zimps = [zimp[imp.index(x)] for x in impurities]
    else:
        impurities = ['Carbon']
        zimps = [6]
        
    from pyfidasim.input_preparation.W7X.plasma_profiles_from_hdf5 \
        import plasma_profiles_from_hdf5 
    profiles = plasma_profiles_from_hdf5(file=file, impurities = impurities,
                                         zimps=zimps)
    
    return profiles

def start_nbiparams_transp(FIDASIM, transp):
    doplt = variable_check(FIDASIM,"nbi_plot",bool,optional=True,
                           default_val=False)
    nbi_mass = variable_check(FIDASIM,"nbi_mass",(float,int))

    from pyfidasim.TRANSP.nbi_parameters import nbi_parameters_transp
    nbiparams = nbi_parameters_transp(transp, doplt=doplt)
    nbiparams['ab'] = nbi_mass
    
    return nbiparams

def start_nbiparams_machine(FIDASIM):
    if FIDASIM['machine'] == 'W7X':
        shot_number = variable_check(FIDASIM,"shot_num",str,optional=True,
                              default_val='20180920.042')
        t_start = variable_check(FIDASIM,"t_start",(float,int),optional=True,
                              default_val=6.5)
        t_stop = variable_check(FIDASIM,"t_stop",(float,int),optional=True,
                              default_val=6.52)
        if "nbi_cur_frac" in FIDASIM.keys():  
            if isinstance(FIDASIM['nbi_cur_frac'],list):
                fractions = FIDASIM['nbi_cur_frac']
            else:
                raise Exception("The key nbi_cur_frac must be a list")
            if len(np.shape(fractions)) != 1:
                raise Exception("The key nbi_cur_frac does not have just 1 "+\
                                "dimension")
            elif not all(isinstance(x, float) for x in fractions):
                raise Exception("The key nbi_cur_frac contains elements that"+\
                                " are not float types")
        else:
            fractions=None
        debug = variable_check(FIDASIM,"nbi_debug",bool,optional=True,
                               default_val=False)
        default = variable_check(FIDASIM,"nbi_default",bool,optional=True,
                               default_val=False)
        nbi_mass = variable_check(FIDASIM,"nbi_mass",(float,int))
    
    from pyfidasim.input_preparation.W7X.nbi_parameters import nbi_parameters
    nbiparams = nbi_parameters(shot_number=shot_number, t_start=t_start, 
                                t_stop=t_stop, fractions=fractions, 
                                debug=debug, default=default)
    nbiparams['ab'] = nbi_mass
    
    return nbiparams

def start_grid3d(FIDASIM,sgrid):
    drz = variable_check(FIDASIM,"grid_drz",(float,int),optional=True,
                          default_val=2.)
    if "u_range" in FIDASIM.keys():  
        if isinstance(FIDASIM['u_range'],list):
            u_range = FIDASIM['u_range']
        else:
            raise Exception("The key u_range must be a list")
        if len(np.shape(u_range)) != 1:
            raise Exception("The key u_range does not have just 1 dimension")
        elif np.shape(u_range)[0] != 2:
            raise Exception("The key u_range is not length 2")
        if not all(isinstance(x, (float,int)) for x in u_range):
            raise Exception("The key u_range contains elements that "+\
                            "are not float or int types")
    else:
        u_range=None
    du = variable_check(FIDASIM,"du",(float,int),optional=True,
                          default_val=1.)
    dvw = variable_check(FIDASIM,"dvw",(float,int),optional=True,
                          default_val=1.)
    v_width = variable_check(FIDASIM,"v_width",(float,int),optional=True,
                          default_val=5)
    w_width = variable_check(FIDASIM,"w_width",(float,int),optional=True,
                          default_val=5)
    
    from pyfidasim.grid3d import define_grid3d
    grid3d = define_grid3d(sgrid,drz=drz,u_range=u_range,du=du,dvw=dvw, 
                           v_width=v_width,w_width=w_width)
    
    return grid3d