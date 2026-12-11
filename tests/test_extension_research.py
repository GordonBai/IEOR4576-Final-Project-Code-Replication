import numpy as np
import pandas as pd

from network_momentum.extension_controls import class_peer_features
from network_momentum.extension_inference import block_sums, paired_returns
from network_momentum.extension_latency import local_targets, blended_directions


def test_class_peers_exclude_own_entire_family_and_collapse_duplicate_votes():
    idx = pd.MultiIndex.from_product([[pd.Timestamp("2004-01-05")], ["CL","ZU","NR","CC"]], names=["date","asset"])
    own = pd.DataFrame({"x":[3.,3.,9.,7.]}, index=idx)
    mapping = pd.DataFrame({"mapping_type":["shared_family_proxy"]*2,"paper_ticker":["CL","ZU"],"lseg_contrcode":[1986]*2})
    fit = class_peer_features(own,mapping)
    np.testing.assert_allclose(fit["x"], [8,8,5,6])


def test_local_labels_bridge_only_observed_sessions_and_respect_breaks():
    dt = pd.bdate_range("2020-02-03",periods=7)
    r = pd.DataFrame({"CL":[0,.02,np.nan,.03,.04,np.nan,.05]},index=dt)
    quotes = pd.DataFrame({"CL":[10,11,np.nan,12,13,14,15]},index=dt)
    vol = pd.DataFrame(1.,index=dt,columns=["CL"])
    labels = local_targets(r,quotes,vol,2).xs("CL",level="asset")
    np.testing.assert_allclose(labels.loc[dt[0], "signal"], (1.02*1.03-1)/np.sqrt(2))
    np.testing.assert_allclose(labels.loc[dt[0], "fill"], (1.03*1.04-1)/np.sqrt(2))
    assert labels.loc[dt[0], "label_end"] == dt[4]
    assert np.isnan(labels.loc[dt[1], "fill"])
    assert dt[2] not in labels.index


def test_cohort_blend_expires_on_local_quotes_and_does_not_backfill():
    dates=pd.bdate_range("2020-02-03",periods=5)
    price=pd.DataFrame({"CL":[1,np.nan,1,1,1]},index=dates)
    idx=pd.MultiIndex.from_tuples([(dates[0],"CL"),(dates[3],"CL")],names=["date","asset"])
    result=blended_directions(pd.Series([1.,-1.],index=idx),price,2)
    np.testing.assert_allclose(result.values,[.5,.5,-.5,-.5])
    assert dates[1] not in result.index.get_level_values("date")


def test_date_block_bootstrap_retains_fold_size_and_paired_identity():
    dt=pd.bdate_range("2001-01-01",periods=100)
    vals=np.tile([2.,1.],(100,1))
    draws=block_sums(vals,np.repeat([1,2],50),length=12,draws=19)
    np.testing.assert_allclose(draws,np.tile([200.,100.],(20,1)))
    pnl=pd.Series(np.sin(np.arange(len(dt)))*.01,index=dt)
    for row in paired_returns(pnl,pnl,["2000-2004"]):
        assert row["estimate"] == row["lo95"] == row["hi95"] == 0
