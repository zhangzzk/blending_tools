import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from astropy.io import fits
from astropy import wcs

import galsim

import argparse
from time import time

import sys,os
sys.path.append("/home/z/Zekang.Zhang/utils/")
import shape

from mpi4py import MPI




def get_shape(stamp, psf_im, methods=['ngmix']):
    
    if 'galsim' in methods:
    
        try:
            # galsim shape measurement
            g_galsim = shape.galsim_EstimateShear(stamp, psf_im)
        except Exception as e:
            g_galsim = np.array([-1.,-1.])
            
    else:
        g_galsim = np.array([-1.,-1.])
        
    if 'ngmix' in methods:
        
        try:
            # ngmix shape measurement
            obs = shape.make_obs(stamp, psf_im, scale) # currently no masking and no weights; maybe deserces an update in the future
            g_ngmix = shape.ngmix_psf_correct(obs)['g']
        except Exception as e:
            print('Failed measurement on source %d with ngmix: %s'%(i,e))
            g_ngmix = np.array([-1.,-1.])
            
    else:
        g_ngmix = np.array([-1.,-1.])
        
    
    gg = np.append(g_galsim,g_ngmix)
    return gg

        
        
        
if __name__ == '__main__':

    # Instantiate the parser
    parser = argparse.ArgumentParser(description='Optional app description')

    #
    parser.add_argument('path', type=str,
                        help='Image path')
    parser.add_argument('--case_start', type=int, default=0,
                        help='The index of the starting case')
    parser.add_argument('--shear_case', type=float, default=0.1,
                        help='The index of the shear case')
    parser.add_argument('--realizations', type=str, default='0,1',
                        help='The index of the realization')
    parser.add_argument('--stamp_size', type=int, default=96,
                        help='Stamp size in pixels')
    parser.add_argument('--use_pos', type=str, default='true',
                        help='The positions used for shape measurement')
    parser.add_argument('--only_primaries', type=str, default='true',
                        help='necessary to get only the primaries out')
    parser.add_argument('--tile_name', type=str, default="tile180.0_-0.5",
                    help='which tile to measure')
    parser.add_argument('--pixel_scale', type=float, default=0.2,
                help='pixel scale')
    


    args = parser.parse_args()
    path_, case_start, shear_case, realizations, stamp_size, use_pos, only_primaries, tile_name, scale = args.path, args.case_start, args.shear_case, args.realizations.split(','), args.stamp_size, args.use_pos, args.only_primaries, args.tile_name, args.pixel_scale
    
    # options
    # only_primaries = True
    # Survey specs
    # scale = 0.2 # pixel scale in arcsec
    
    comm = MPI.COMM_WORLD
    rank = comm.Get_rank() # get your process ID
    size = comm.Get_size()
    
    start = time()
    
    # adaptive realization number based on measured SNR
    if 'd' in realizations:
        nreal0 = int(realizations[1])
        nreal = int(realizations[2])
        case = 'case'+str(rank+case_start)
        
    elif realizations == ['0','1']:
        nreal0 = 0
        nreal = 1
        case = 'case'+str(rank+case_start)
    
    else:
        nreals = pd.read_feather(path_+'/snr_catalogue.feather')['nreal'].astype(int)
        nreal0 = 1
        # nreal = nreals[rank+case_start].astype(int)

        nreals_idx =  np.where((nreals>=int(realizations[0]))\
                              &(nreals<int(realizations[1])))[0]
        if rank == 0:
            print('Number of cases within this realization range: ', nreals_idx.shape)
        nreal = nreals[nreals_idx[rank+case_start]]
        case = 'case'+str(nreals_idx[rank+case_start])
    
    case = case+'_%.1f'%shear_case


    # iterating over realizations
    for i in range(nreal0,nreal):
    
        real = 'real'+str(i)
        path = path_ + '/%s/%s/'%(case,real)

        if use_pos == 'true':
            out_name = '_true_position'
            catalogue_name = path+f'/catalogues/input/gals_info_{tile_name}.feather'
        elif use_pos == 'detect':
            out_name = '_detect_position'
            catalogue_name = path+f'/catalogues/SExtractor/{tile_name}_bandr_rot0.feather'
            match_name = path+f'/catalogues/CrossMatch/{tile_name}_rot0_matched.feather'
        elif use_pos == 'real0_detect':
            print('Shape measurements using only real0 detections.')
            out_name = '_detect_position'
            catalogue_name = path_+'/%s/%s/'%(case,'real0')+f'/catalogues/SExtractor/{tile_name}_bandr_rot0.feather'
            match_name = path_+'/%s/%s/'%(case,'real0')+f'/catalogues/CrossMatch/{tile_name}_rot0_matched.feather'
        elif use_pos == 'noshear':
            out_name = '_noshear_position'
            catalogue_name = path_+'/%s_2/%s/'%(case,real)+f'/catalogues/SExtractor/{tile_name}_bandr_rot0.feather'
            match_name = path_+'/%s_2/%s/'%(case,real)+f'/catalogues/CrossMatch/{tile_name}_rot0_matched.feather'
            
        out_name += f'_{tile_name}'

        science_image_name = path+f'/images/original/-BACKGROUND/{tile_name}_bandr_rot0.fits'
        # science_image_name = path+f'/images/original/{tile_name}_bandr_rot0.fits'
        psf_image_name = path+f'/images/original/psf_{tile_name}_bandr/psf_ima.fits'

        # run()
        #-------------------
        ### Load files
  
        shape_path = path+'/catalogues/Shapes/'
        if os.path.isfile(shape_path+f'shape_catalogue{out_name}.feather'):
            # jump if already measured
            print('Shape catalogue exists. Skipping.')
        else:
            # Create the folder if it doesn't exist
            try:
                os.makedirs(shape_path)
            except:
                print("Shape path exists but keep going measuring shapes.")

            # images
            gal_im, gal_im_header = fits.getdata(science_image_name, header=True)
            psf_im = fits.getdata(psf_image_name)

            # if only measure primaries
            input_cat = pd.read_feather(path+f'/catalogues/input/gals_info_{tile_name}.feather')
            total_num = input_cat.shape[0] # get the total number simulated; first half is the primary
            # print(total_num)
            if only_primaries=='true':
                index = np.arange(0,total_num/2).astype(int)
            else:
                index = np.arange(0,total_num).astype(int)

            if use_pos == 'true':
                # catalogues
                gal_cat_det = pd.read_feather(catalogue_name)

                matched = index
                ra, dec = gal_cat_det['RA_input'][matched].array, gal_cat_det['DEC_input'][matched].array
                w = wcs.WCS(gal_im_header)
                [x,y] = w.wcs_world2pix(ra,dec,1)
                num = x.shape[0]
            else:
                gal_cat_det = pd.read_feather(catalogue_name)
                gal_cat_mat = pd.read_feather(match_name)

                comm, ind1, ind2 = np.intersect1d(gal_cat_mat['id_input'], index, return_indices=True)
                matched = gal_cat_mat['id_detec'][ind1]-1 # this -1?
                x, y = gal_cat_det['X_IMAGE'][matched].array, gal_cat_det['Y_IMAGE'][matched].array
                num = x.shape[0]

                # free up some space to avoid memory overflow
                del gal_cat_mat, input_cat
            

            #----------------------
            
            # measure
            gg = np.full((num,4),-1.)
            for i in range(num):
                x_, y_ = x[i], y[i]
                # print(stamp_size)
                stamp = shape.cutout(gal_im,x_,y_,stamp_size=stamp_size)
                del gal_im # delete gal_im to release memory
                gg[i,:] = get_shape(stamp, psf_im)
                if i == 4:
                    plt.subplot(1,2,1)
                    plt.imshow(stamp)
                    plt.subplot(1,2,2)
                    plt.imshow(psf_im)
                    plt.savefig('test.png')

                gal_im = fits.getdata(science_image_name)

            #----------------------

            #### Save results to file
            shapes_cat = np.full((gal_cat_det.shape[0],4),-1.)
            shapes_cat[matched,:] = gg

            gal_cat_det['GALSIM_G1'] = shapes_cat[:,0]
            gal_cat_det['GALSIM_G2'] = shapes_cat[:,1]
            gal_cat_det['NGMIX_G1'] = shapes_cat[:,2]
            gal_cat_det['NGMIX_G2'] = shapes_cat[:,3]

            gal_cat_det.to_feather(shape_path+'shape_catalogue%s.feather'%out_name)
        
    
    # print('RANK %s FINISHED: %.2f mins.'%(rank,(time()-start)/60))
    
    
    