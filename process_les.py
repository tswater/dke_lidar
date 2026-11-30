import pickle
import numpy as np
import netCDF4 as nc
import os
from neonutil.tswutil import calculate_length_scale,angle_between

#### Parameters, folders and constants
lestdir='/run/media/tswater/Elements/LES/trim/' # trim directory
lesdir ='/run/media/tswater/Elements/LES/compressed/'
outfolder ='/home/tsw35/soteria/dke_lidar/pickle_tsw/dke_mke_tke_tsw.pkl'

nets = [] # network sizes to check
niters = 100 # number of network iterations

#### Prep
daylist=[]

for day in os.listdir(lesdir):
    if '_01' in day:
        continue
    else:
        daylist.append(day)

daylist.sort()

#### Random Network Preparation

net_x = np.zeros((len(nets),niters))
net_y = np.zeros((len(nets),niters))
# FIXME make network

#### Processing
for day in daylist:
    print('Asessing '+day,flush=True)

    ### Initialize data you want to read
    # kinetic energies
    dkez_hmg = np.zeros((15,226))
    dkez_het = np.zeros((15,226))
    dkexy_hmg = np.zeros((15,226))
    dkexy_het = np.zeros((15,226))

    mkez_hmg = np.zeros((15,226))
    mkez_het = np.zeros((15,226))
    mkexy_hmg = np.zeros((15,226))
    mkexy_het = np.zeros((15,226))

    # dispersive fluxes
    dwq_hmg = np.zeros((15,226))
    dwq_het = np.zeros((15,226))
    dwt_hmg = np.zeros((15,226))
    dwt_het = np.zeros((15,226))

    # turbulent fluxes (Verified Jason's are real)
    wq_hmg = np.zeros((15,226))
    wq_het = np.zeros((15,226))
    wt_hmg = np.zeros((15,226))
    wt_het = np.zeros((15,226))

    # other profiles
    density = np.zeros((15,226))
    height = np.zeros((226,))

    # network values
    net_dke_hmg = np.zeros((len(nets),niters))
    net_mke_hmg = np.zeros((len(nets),niters))
    net_dwq_hmg = np.zeros((len(nets),niters))
    net_dwt_hmg = np.zeros((len(nets),niters))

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
        dkez,dkexy,mkez,mkexy,dwq,dwt = get_dispersive_metrics(fpt)
        dkez_het[h,:]  = dkez[:]
        dkexy_het[h,:] = dkexy[:]
        mkez_het[h,:]  = mkez[:]
        mkexy_het[h,:] = mkexy[:]
        dwq_het[h,:]   = dwq[:]
        dwt_het[h,:]   = dwt[:]

        # compute dispersive metrics for homogeneous LES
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
        lh = fpt['AVS_LH'][:]
        sh = fpt['AVS_LH'][:]
        tsk = fpt['AVS_TSK'][:]

        wq0[h]       = np.nanmean(lh)
        wt0[h]       = np.nanmean(sh)
        cov_wq0[h]   = np.nanstd(lh)/wq0[h]
        cov_wt0[h]   = np.nanstd(sh)/wt0[h]
        mean_tsk[h]  = np.nanmean(tsk)
        cov_tsk[h]   = np.nanstd(tsk)/mean_tsk[h]

        # FIXME get alpha, etc.
        vector_wind = [np.nanmean(fpt['AVV_U'][0,0:10,:,:]),np.nanmean(fpt['AVV_V'][0,0:10,:,:])]
        angle_wind[h] = angle_between(vector_wind,[1,0])
        grad=np.gradient(tsk)
        vector_tsk = [np.nanmean(grad[0]),np.nanmean(grad[1])]
        angle_tsk[h] = angle_between(vector_tsk,[1,0])


        h = h + 1


        # load core data
        q=fp['AVV_QV'][0,:]
        t=fp['AVV_THV'][0,:]
        u=fp['AVV_U'][0,:]
        v=fp['AVV_V'][0,:]
        w=fp['AVV_W'][0,:]
        z=fp['AVP_Z'][0,:]
        rho=fp['AVP_RHO'][0,:]




def get_les_dke(u,v,w,z,rho):
    dke=np.zeros((226,))
    mke=np.zeros((226,))
    weight=np.zeros((226,))
    for k in range(226):
        mke[k]=(np.nanmean(u[0,k,:,:])**2+np.nanmean(v[0,k,:,:])**2+np.nanmean(w[0,k,:,:])**2)*0.5
        u2=u[0,k,:,:]-np.nanmean(u[0,k,:,:])
        v2=v[0,k,:,:]-np.nanmean(v[0,k,:,:])
        w2=w[0,k,:,:]-np.nanmean(w[0,k,:,:])
        dke[k]=0.5*(np.nanvar(u2)+np.nanvar(v2)+np.nanvar(w2))
    weight[1:]=z[1:]-z[0:-1]
    weight[0]=z[0]
    idx=int(np.where(z>500)[0][0])
    return dke,mke,weight,idx

out={}

nets=pickle.load(open(netfile,'rb'))
netlist=list(nets.keys())

for day in daylist:
    print('Asessing '+day,flush=True)
    out[day[4:12]]={}
    for j in range(len(netlist)):
        out[day[4:12]][netlist[j]]={'dke':float('nan'),'mke':float('nan'),'tke':float('nan'),\
                                    'dkes':np.zeros((100,)),'mkes':np.zeros((100,))}
    dke_=np.zeros((6,226))
    mke_=np.zeros((6,226))
    tke_=np.zeros((6,226))
    weight_=np.zeros((6,226))
    idx_=np.zeros((6,))
    yr=day[4:8]
    mn=day[8:10]
    dy=day[10:12]

    i=0
    for hour in [15,16,17,18,19,20]:
        print('   '+str(hour)+':',end='',flush=True)
        fp=nc.Dataset(lesdir+day+'/diag_d01_'+yr+'-'+mn+'-'+dy+'_'+str(hour)+':00:00','r')
        u=fp['AVV_U'][:]
        v=fp['AVV_V'][:]
        w=fp['AVV_W'][:]
        z=fp['AVP_Z'][0,:]
        rho=fp['AVP_RHO'][0,:]
        dke_[i,:],mke_[i,:],weight_[i,:],idx_[i]=get_les_dke(u,v,w,z,rho)

        print('*',end='',flush=True)
        for j in range(len(netlist)):
            nsz=netlist[j]
            iters=nets[nsz]
            for it in range(len(iters)):
                tows=nets[nsz][it]
                uu=np.zeros((nsz,226))
                vv=np.zeros((nsz,226))
                ww=np.zeros((nsz,226))
                tt=0
                for tow in range(len(tows)):
                    uu[tt,:]=u[0,:,tows[tow][0],tows[tow][1]]
                    vv[tt,:]=v[0,:,tows[tow][0],tows[tow][1]]
                    ww[tt,:]=w[0,:,tows[tow][0],tows[tow][1]]
                    tt=tt+1
                mke=0.5*(np.mean(uu,axis=0)**2+np.mean(vv,axis=0)**2+np.mean(ww,axis=0)**2)
                dke=0.5*(np.var(uu,axis=0,ddof=1)+np.var(vv,axis=0,ddof=1)+np.var(ww,axis=0,ddof=1))

                mke=np.sum((weight_[i,:]*mke)[0:int(idx_[i])])/np.sum(weight_[i,:][0:int(idx_[i])])
                dke=np.sum((weight_[i,:]*dke)[0:int(idx_[i])])/np.sum(weight_[i,:][0:int(idx_[i])])

                # add 1/6th to get mean over the 6 hours
                out[day[4:12]][nsz]['dkes'][it]=out[day[4:12]][nsz]['dkes'][it]+dke/6
                out[day[4:12]][nsz]['mkes'][it]=out[day[4:12]][nsz]['mkes'][it]+mke/6

            print('.',end='',flush=True)
            out[day[4:12]][nsz]['dke']=np.nanmedian(out[day[4:12]][nsz]['dkes'])
            out[day[4:12]][nsz]['mke']=np.nanmedian(out[day[4:12]][nsz]['mkes'])

        fp.close()
        i=i+1
        print()
    dke_=(weight_*dke_)
    mke_=(weight_*mke_)
    tke_=(weight_*tke_)
    dke=[]
    mke=[]
    tke=[]
    idx=int(np.nanmean(idx_))
    for i in range(6):
        dke.append(np.sum(dke_[i,0:idx])/np.sum(weight_[i,0:idx]))
        mke.append(np.sum(mke_[i,0:idx])/np.sum(weight_[i,0:idx]))
        tke.append(np.sum(tke_[i,0:idx])/np.sum(weight_[i,0:idx]))
    out[day[4:12]][0]={'dke':np.nanmean(dke),'mke':np.nanmean(mke),'tke':np.nanmean(tke)}

pickle.dump(out,open(outfile,'wb'))

