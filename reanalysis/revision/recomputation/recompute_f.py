import tiledbsoma, pandas as pd, sys
uri="s3://cellxgene-data-public/cell-census/2023-07-25/soma/census_data/homo_sapiens"
ctx=tiledbsoma.SOMATileDBContext(tiledb_config={"vfs.s3.region":"us-west-2","vfs.s3.no_sign_request":"true"})
with tiledbsoma.open(uri,context=ctx) as exp:
    t=exp.obs.read(value_filter="dataset_id == \x279f222629-9e39-47d0-b83f-e08d610c7479\x27",column_names=["donor_id","is_primary_data","assay"]).concat().to_pandas()
print("rows",len(t),"primary",int(t.is_primary_data.sum()))
asg=pd.read_csv("/path/to/cellcleanroom_work/work/revision/D_lung_encoders/data/lung/assignments.csv",usecols=["donor_id"])
don=set(asg.donor_id.unique()); print("D donors",len(don))
print("exact donor_id matches in census:", len(don & set(t.donor_id.astype(str).unique())))
tok={d[-7:] for d in don}
sub=t[t.donor_id.astype(str).apply(lambda s: any(s.endswith(k) for k in tok))]
print("rows of D donors (suffix match)",len(sub),"donors",sub.donor_id.nunique(),"primary rows",int(sub.is_primary_data.sum()))
print(sub.donor_id.astype(str).head(3).tolist())
