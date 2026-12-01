import pickle
import numpy as np
import netCDF4 as nc
import os
from neonutil.tswutil import calculate_length_scale, angle_between, upscale_2d

#### Parameters, folders and constants
lestdir='/run/media/tswater/Elements/LES/trim/' # trim directory
lesdir ='/run/media/tswater/Elements/LES/compressed/'
outfolder ='/home/tswater/tyche/data/dke_peter/dflux_les/'

nets = [] # network sizes to check
niters = 100 # number of network iterations
zles   = 226

############## HELPER FUNCTION GET DISPERSIVE #####################
def get_dispersive(fp,xl=None,yl=None):
    q=fp['AVV_QV'][0,:]
    t=fp['AVV_THV'][0,:]
    u=fp['AVV_U'][0,:]
    v=fp['AVV_V'][0,:]
    w=fp['AVV_W'][0,:]

    # get ubar, vbar, wbar, tbar, qbar by level
    ubar = np.nanmean(u,axis=(1,2))
    vbar = np.nanmean(v,axis=(1,2))
    wbar = np.nanmean(w,axis=(1,2))
    qbar = np.nanmean(q,axis=(1,2))
    tbar = np.nanmean(t,axis=(1,2))

    # expand back to 3D
    ubar = np.broadcast_to(ubar,u.shape)
    vbar = np.broadcast_to(vbar,v.shape)
    wbar = np.broadcast_to(wbar,w.shape)
    qbar = np.broadcast_to(qbar,q.shape)
    tbar = np.broadcast_to(tbar,t.shape)

    # compute primes
    up = u-ubar
    vp = v-vbar
    wp = w-wbar
    qp = q-qbar
    tp = t-tbar

    # compute metrics
    dkez  = 0.5*np.mean(wp*wp,axis=(1,2))
    dkexy = 0.5*np.mean(up*up,axis=(1,2))+0.5*np.mean(vp*vp,axis=(1,2))
    mkez  = 0.5*wbar**2
    mkexy = 0.5*ubar**2 + 0.5*vbar**2
    dwq   = np.nanmean(qp*wp,axis=(1,2))
    dwt   = np.nanmean(tp*wp,axis=(1,2))

    if xl is None:
        return dkez,dkexy,mkez,mkexy,dwq,dwt
    else:
        # get density weighting
        z=fp['AVP_Z'][0,:]
        rho=fp['AVP_RHO'][0,:]

        idx=int(np.where(z>500)[0][0])

        weight = np.zeros((zles,))
        weight[1:]=z[1:]-z[0:-1]
        weight[0]=z[0]
        weight = weight*rho
        weight = weight[0:idx]

        n1 = np.zeros((len(nets),niters)) # network dke for this hour
        n2 = np.zeros((len(nets),niters)) # network mke for this hour
        n3 = np.zeros((len(nets),niters)) # network dqw for this hour
        n4 = np.zeros((len(nets),niters)) # network dtw for this hour

        for net in range(len(nets)): # iterate through network sizes
            for it in range(niters): # random network configurations
                x = xl[net,:,it] # get x values
                y = yl[net,:,it] # get y values
                uu = u[0:idx,x,y]
                vv = v[0:idx,x,y]
                ww = w[0:idx,x,y]
                tt = t[0:idx,x,y]
                qq = q[0:idx,x,y]

                # get ubar, vbar, wbar, tbar, qbar by level
                ubar = np.nanmean(uu,axis=(1))
                vbar = np.nanmean(vv,axis=(1))
                wbar = np.nanmean(ww,axis=(1))
                qbar = np.nanmean(qq,axis=(1))
                tbar = np.nanmean(tt,axis=(1))

                # expand back to 3D
                ubar = np.broadcast_to(ubar,uu.shape)
                vbar = np.broadcast_to(vbar,vv.shape)
                wbar = np.broadcast_to(wbar,ww.shape)
                qbar = np.broadcast_to(qbar,qq.shape)
                tbar = np.broadcast_to(tbar,tt.shape)

                # compute primes
                up = uu-ubar
                vp = vv-vbar
                wp = ww-wbar
                qp = qq-qbar
                tp = tt-tbar

                # compute metrics
                dke_  = 0.5*np.mean(wp*wp,axis=(1))+0.5*np.mean(up*up,axis=(1))+0.5*np.mean(vp*vp,axis=(1))
                mke_  = 0.5*wbar**2+0.5*ubar**2 + 0.5*vbar**2
                dwq_  = np.nanmean(qp*wp,axis=(1))
                dwt_  = np.nanmean(tp*wp,axis=(1))

                # integrate and save
                n1[net,it] = np.sum(dke_*weight)/np.sum(weight)
                n2[net,it] = np.sum(mke_*weight)/np.sum(weight)
                n3[net,it] = np.sum(dwq_*weight)/np.sum(weight)
                n4[net,it] = np.sum(dwt_*weight)/np.sum(weight)

        return dkez,dkexy,mkez,mkexy,dwq,dwt,n1,n2,n3,n4


###################### RUNNING THINGS #######################################

#### Prep
daylist=[]

for day in os.listdir(lesdir):
    if '_01' in day:
        continue
    else:
        daylist.append(day)
daylist.sort()

#### Random Network Preparation

net_x = np.zeros((len(nets),max(nets),niters))
net_y = np.zeros((len(nets),max(nets),niters))
minidx = 20
maxidx = 380
for i in range(len(nets)):
    for j in range(nets[i]):
        net_x[i,j,:] = np.random.randint(minidx,maxidx,niters)
        net_y[i,j,:] = np.random.randint(minidx,maxidx,niters)

#### Processing
for day in daylist:
    print('Asessing '+day,flush=True)

    ### Initialize data you want to read
    # kinetic energies
    dkez_hmg = np.zeros((15,zles))
    dkez_het = np.zeros((15,zles))
    dkexy_hmg = np.zeros((15,zles))
    dkexy_het = np.zeros((15,zles))

    mkez_hmg = np.zeros((15,zles))
    mkez_het = np.zeros((15,zles))
    mkexy_hmg = np.zeros((15,zles))
    mkexy_het = np.zeros((15,zles))

    # dispersive fluxes
    dwq_hmg = np.zeros((15,zles))
    dwq_het = np.zeros((15,zles))
    dwt_hmg = np.zeros((15,zles))
    dwt_het = np.zeros((15,zles))

    # turbulent fluxes (Verified Jason's are real)
    wq_hmg = np.zeros((15,zles))
    wq_het = np.zeros((15,zles))
    wt_hmg = np.zeros((15,zles))
    wt_het = np.zeros((15,zles))

    # other profiles
    density = np.zeros((15,zles))
    height = np.zeros((zles,))

    # network values
    net_dke_hmg = np.zeros((len(nets),niters))
    net_mke_hmg = np.zeros((len(nets),niters))
    net_dwq_hmg = np.zeros((len(nets),niters))
    net_dwt_hmg = np.zeros((len(nets),niters))

    net_dke_het = np.zeros((len(nets),niters))
    net_mke_het = np.zeros((len(nets),niters))
    net_dwq_het = np.zeros((len(nets),niters))
    net_dwt_het = np.zeros((len(nets),niters))

    # Surface Characteristics
    wq0 = np.zeros((15,))
    wt0 = np.zeros((15,))
    cov_wq0 = np.zeros((15,))
    cov_wt0 = np.zeros((15,))
    mean_tsk = np.zeros((15,))
    cov_tsk = np.zeros((15,))
    angle_wind = np.zeros((15,))
    angle_tsk  = np.zeros((15,))
    hlength = np.zeros((15,))

    ##### LOOP PREPARATIONS
    # make a list of hours sort of
    hourlist = []
    for hour in os.listdir(lesdir+day+'/'):
        if '_12_' in hour:
            continue
        hourlist.append(hour[9:22])
    hourlist.sort()

    ###### Looooop
    # read trim files
    fpt_trim = nc.Dataset(lestdir+'trim'+day[0:-2]+'00','r')
    fpg_trim = nc.Dataset(lestdir+'trim'+day[0:-2]+'01','r')

    h = 0
    for hour in hourlist:
        fpt = nc.Dataset(lesdir+day[0:-2]+'00/'+'diag_d01_'+hour+'_compress.nc','r')
        fpg = nc.Dataset(lesdir+day[0:-2]+'01/'+'diag_d01_'+hour+'_compress.nc','r')

        # get despersive metrics computed for heterogeneous LES
        if h in [2,3,4,5,6,7]:
            dkez,dkexy,mkez,mkexy,dwq,dwt,n1,n2,n3,n4 = get_dispersive_metrics(fpt,net_x,net_y)
            net_dke_het = net_dke_het+n1*(1.0/6.0)
            net_mke_het = net_mke_het+n2*(1.0/6.0)
            net_dwq_het = net_dwq_het+n3*(1.0/6.0)
            net_dwt_het = net_dwt_het+n4*(1.0/6.0)
        else:
            dkez,dkexy,mkez,mkexy,dwq,dwt = get_dispersive_metrics(fpt)
        dkez_het[h,:]  = dkez[:]
        dkexy_het[h,:] = dkexy[:]
        mkez_het[h,:]  = mkez[:]
        mkexy_het[h,:] = mkexy[:]
        dwq_het[h,:]   = dwq[:]
        dwt_het[h,:]   = dwt[:]

        # compute dispersive metrics for homogeneous LES
        if h in [2,3,4,5,6,7]:
            dkez,dkexy,mkez,mkexy,dwq,dwt,n1,n2,n3,n4 = get_dispersive_metrics(fpg,net_x,net_y)
            net_dke_hmg = net_dke_hmg+n1*(1.0/6.0)
            net_mke_hmg = net_mke_hmg+n2*(1.0/6.0)
            net_dwq_hmg = net_dwq_hmg+n3*(1.0/6.0)
            net_dwt_hmg = net_dwt_hmg+n4*(1.0/6.0)
        else:
            dkez,dkexy,mkez,mkexy,dwq,dwt = get_dispersive_metrics(fpg)
        dkez_hmg[h,:]  = dkez[:]
        dkexy_hmg[h,:] = dkexy[:]
        mkez_hmg[h,:]  = mkez[:]
        mkexy_hmg[h,:] = mkexy[:]
        dwq_hmg[h,:]   = dwq[:]
        dwt_hmg[h,:]   = dwt[:]

        # get needed surface metrics, etc.
        if h == 0:
            height[:] = fpg['AVP_Z'][0,:]
        density[h,:] = fpg['AVP_RHO'][0,:]
        rhocp = 1004.64*density[h,0]
        rholv = 2500827*density[h,0]
        lh = fpt['AVS_LH'][:]/rholv
        sh = fpt['AVS_SH'][:]/rhocp
        tsk = fpt['AVS_TSK'][:]

        wq0[h]       = np.nanmean(lh)
        wt0[h]       = np.nanmean(sh)
        cov_wq0[h]   = np.nanstd(lh)/wq0[h]
        cov_wt0[h]   = np.nanstd(sh)/wt0[h]
        mean_tsk[h]  = np.nanmean(tsk)
        cov_tsk[h]   = np.nanstd(tsk)/mean_tsk[h]

        # surface het lengthscale
        tsk_upscale = upscale_2d(tsk,8)
        hlength[h] = calculate_length_scale(tsk_upscale,dx=2000,nbins=20)

        # angles
        vector_wind = [np.nanmean(fpt['AVV_U'][0,0:10,:,:]),np.nanmean(fpt['AVV_V'][0,0:10,:,:])]
        angle_wind[h] = angle_between(vector_wind,[1,0])
        grad=np.gradient(tsk)
        vector_tsk = [np.nanmean(grad[0]),np.nanmean(grad[1])]
        angle_tsk[h] = angle_between(vector_tsk,[1,0])

        # trim file data (flux profiles)
        idxt = int(fpt['XTIME'][0]/10.0)
        wq_hmg = fpg_trim['wqv'][idxt,:]
        wq_het = fpt_trim['wgv'][idxt,:]
        wt_hmg = fpg_trim['wthl'][idxt,:]
        wt_het = fpt_trim['wthl'][idxt,:]


        h = h + 1

    # create and output to netCDF file
    fpo=nc.Dataset(outfolder+day[0:-2]+'stats.nc','w')

    # add dimensions
    fpo.createDimension('bottom_top',zles)
    fpo.createDimension('time',15)
    fpo.createDimension('iteration',niters)
    fpo.createDimension('tower',max(nets))
    fpo.createDimension('network',len(nets))

    ######### VARIABLE OUTPUTTING ################################
    # hmg dispersive variables
    fpo.createVariable('dkez_hmg','f4',('time','bottom_top'))
    fpo['dkez_hmg'][:]=dkez_hmg[:]
    fpo.createVariable('dkexy_hmg','f4',('time','bottom_top'))
    fpo['dkexy_hmg'][:]=dkexy_hmg[:]
    fpo.createVariable('mkez_hmg','f4',('time','bottom_top'))
    fpo['mkez_hmg'][:]=mkez_hmg[:]
    fpo.createVariable('mkexy_hmg','f4',('time','bottom_top'))
    fpo['mkexy_hmg'][:]=mkexy_hmg[:]
    fpo.createVariable('dwq_hmg','f4',('time','bottom_top'))
    fpo['dwq_hmg'][:]=dwq_hmg[:]
    fpo.createVariable('dwt_hmg','f4',('time','bottom_top'))
    fpo['dwt_hmg'][:]=dwt_hmg[:]
    fpo.createVariable('wq_hmg','f4',('time','bottom_top'))
    fpo['wq_hmg'][:]=wq_hmg[:]
    fpo.createVariable('wt_hmg','f4',('time','bottom_top'))
    fpo['wt_hmg'][:]=wt_hmg[:]

    # het dispersive variables
    fpo.createVariable('dkez_het','f4',('time','bottom_top'))
    fpo['dkez_het'][:]=dkez_het[:]
    fpo.createVariable('dkexy_het','f4',('time','bottom_top'))
    fpo['dkexy_het'][:]=dkexy_het[:]
    fpo.createVariable('mkez_het','f4',('time','bottom_top'))
    fpo['mkez_het'][:]=mkez_het[:]
    fpo.createVariable('mkexy_het','f4',('time','bottom_top'))
    fpo['mkexy_het'][:]=mkexy_het[:]
    fpo.createVariable('dwq_het','f4',('time','bottom_top'))
    fpo['dwq_het'][:]=dwq_het[:]
    fpo.createVariable('dwt_het','f4',('time','bottom_top'))
    fpo['dwt_het'][:]=dwt_het[:]
    fpo.createVariable('wq_het','f4',('time','bottom_top'))
    fpo['wq_het'][:]=wq_het[:]
    fpo.createVariable('wt_het','f4',('time','bottom_top'))
    fpo['wt_het'][:]=wt_het[:]

    # density and height
    fpo.createVariable('rho','f4',('time','bottom_top'))
    fpo['rho'][:]=density[:]
    fpo.createVariable('height','f4',('bottom_top'))
    fpo['height'][:]=height[:]

    # surface characteristics
    fpo.createVariable('wq0','f4',('time'))
    fpo['wq0'][:]=wq0[:]
    fpo.createVariable('cov_wq0','f4',('time'))
    fpo['cov_wq0'][:]=cov_wq0[:]
    fpo.createVariable('wt0','f4',('time'))
    fpo['wt0'][:]=wt0[:]
    fpo.createVariable('cov_wt0','f4',('time'))
    fpo['cov_wt0'][:]=cov_wt0[:]
    fpo.createVariable('cov_tsk','f4',('time'))
    fpo['cov_tsk'][:]=cov_tsk[:]
    fpo.createVariable('tsk','f4',('time'))
    fpo['tsk'][:]=mean_tsk[:]
    fpo.createVariable('angle_wind','f4',('time'))
    fpo['angle_wind'][:]=angle_wind[:]
    fpo.createVariable('angle_tsk','f4',('time'))
    fpo['angle_tsk'][:]=angle_tsk[:]
    fpo.createVariable('lhet','f4',('time'))
    fpo['lhet'][:]=hlength[:]

    # network values
    fpo.createVariable('net_dke_hmg','f4',('network','iteration'))
    fpo['net_dke_hmg'][:]=net_dke_hmg[:]
    fpo.createVariable('net_mke_hmg','f4',('network','iteration'))
    fpo['net_mke_hmg'][:]=net_mke_hmg[:]
    fpo.createVariable('net_dwq_hmg','f4',('network','iteration'))
    fpo['net_dwq_hmg'][:]=net_dwq_hmg[:]
    fpo.createVariable('net_dwt_hmg','f4',('network','iteration'))
    fpo['net_dwt_hmg'][:]=net_dwt_hmg[:]

    fpo.close()

