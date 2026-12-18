# Environment: the LSST Science Pipelines (lsst_distrib, w_2026_51 or later), and an RSP access token
# (https://data.lsst.cloud/auth/tokens) for the Butler and TAP services.
#   LSST_STACK=/path/to/lsst_stack source env.sh
source "${LSST_STACK:?set LSST_STACK to your LSST stack install}/loadLSST.sh"
setup lsst_distrib
export ACCESS_TOKEN=${ACCESS_TOKEN:-$(tr -d '\n' < ~/.data.lsst.cloud.token)}
