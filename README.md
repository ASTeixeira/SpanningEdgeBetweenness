# SpanningEdgeBetweenness
Implementation of Spanning Edge Betweenness Centrality 

Papers published:

-- Teixeira, Andreia Sofia, et al. "Spanning edge betweenness." Workshop on mining and learning with graphs. Vol. 24. 2013

-- Teixeira, Andreia Sofia, et al. "Not seeing the forest for the trees: size of the minimum spanning trees (MSTs) forest and branch significance in MST-based phylogenetic analysis." PloS one 10.3 (2015).

-- Teixeira, Andreia Sofia, Francisco C. Santos, and Alexandre P. Francisco. "Spanning edge betweenness in practice." Complex Networks VII. Springer, Cham, 2016. 3-10.
APA	

# Java Implementation
Java implementation can be found here: https://bitbucket.org/phyloviz/popsim-analysis/src/master/


# SEB implementation details

# General Instructions

Nodes should be sequential as implementation uses indexation (based on node_id, should be integer) and number of nodes.  
Node's id should be integer.

## Exact Measure

### Dependencies:
```
import networkx as nx  
import scipy as sp  
import numpy as np  
from operator import itemgetter  
from disjoint_set import DisjointSetx  
import time  
```

### How to run:

```
python3 SEB.py
```

As of now it computes the Spanning Edge Betweenness for "example_network", also present in this repository.  
Either generate a new "example_network" with intended network's edgelist or change the code, to the new edgelist file's name.  
Another option is to delete the final 2 lines of the code, and use the remaining code as an API.


## Aproximate Measure

The approximated calculation is now pure Python: `approximate_calculation.py` replaces the
former `approximate_calculation.jl`, so **Julia, PyCall and Laplacians.jl are no longer needed**.
The Julia file is kept in the repository for reference only.

### Dependencies:
```
pip install networkx scipy numpy disjoint-set
```
Optional, only useful for very large graphs:
```
pip install pyamg          # algebraic multigrid preconditioner for the iterative solver
pip install scikit-sparse  # CHOLMOD instead of SuperLU for the direct solver
```

### How to run:
```
python3 SEB_weighted_approximation.py <network_edgelist_name> [epsilon]
```

Same options as the exact implementation apply here, the only difference being that the
edgelist file's name is not hardcoded.

The edgelist must have a third column with the edge weights (`u v weight`, integer or not).
`example_network` has no weights, so it cannot be used directly; to give every edge weight 1:
```
sed 's/$/ 1/' example_network > example_network_weighted
```

### What replaced approxchol_lap

The spanning edge betweenness of an edge is its effective resistance
`R(u,v) = (e_u - e_v)^T L^+ (e_u - e_v)`, so all that is needed is a solver for Laplacian
systems -- the role played by `approxchol_lap` in Laplacians.jl. `LaplacianSolver` grounds one
vertex per connected component, which makes the matrix symmetric positive definite, and then
either factorizes it once (CHOLMOD if scikit-sparse is installed, SuperLU otherwise) and reuses
the factorization for every right hand side, or solves it with preconditioned conjugate
gradients (algebraic multigrid if pyamg is installed, Jacobi otherwise). The choice is made
by the `method` parameter (`"auto"`, `"direct"`, `"cg"`).

On top of that:

* components with at most `EXACT_MAX_NODES` (1000 by default) vertices are solved **exactly**,
  reading every resistance out of the inverse of the grounded Laplacian: for those sizes this
  is both faster than sampling and free of approximation error;
* larger components use the same Spielman-Srivastava estimator as the Julia code (a
  Johnson-Lindenstrauss projection with Achlioptas entries), except that the `k x m` projection
  matrix is never materialized -- it is drawn in blocks of columns and the squared norms are
  accumulated block by block, so memory is O(block x (n + m)) instead of O(k x (n + m));
* `epsilon` is now a parameter. The number of linear systems to solve grows as `1/epsilon^2`,
  so the `0.01` hard-coded in the Julia version (~1.2e5 * log2(n) solves) is only affordable on
  toy graphs; the default is `0.1`. Pass `0.01` as the second argument to reproduce it.

Versions used:
```
Python 3.13, numpy 2.5, scipy 1.18, networkx 3.6
```
