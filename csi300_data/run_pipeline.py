"""Open this file in the existing Anaconda Spyder environment and run it."""
from pathlib import Path
import sys

def main():
    here=Path(__file__).resolve().parent
    sys.path.insert(0,str(here))
    sys.path.insert(0,str(here/'.packages'))
    import probe_sources,collect_membership,verify_official_membership,prepare_prices,finalize_audit
    if not (here/'logs/source_probes.json').exists():probe_sources.main()
    collect_membership.main()
    verify_official_membership.main()
    prepare_prices.main()
    finalize_audit.main()

if __name__=='__main__':main()
