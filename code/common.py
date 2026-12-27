"""Paths and the size of the simulations."""
import os
FRAC=float(os.environ.get('FRAC','1'))        # FRAC=0.02 gives a quick test run with 2% of the replications
reps=lambda r:max(4,int(round(r*FRAC)))
DATA=os.path.join(os.path.dirname(os.path.abspath(__file__)),'..','data',''); RES=os.path.join(os.path.dirname(os.path.abspath(__file__)),'..','results',''); os.makedirs(RES,exist_ok=True)
