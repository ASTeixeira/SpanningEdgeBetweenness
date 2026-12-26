import networkx as nx
import sys
import scipy as sp
import scipy.sparse
import numpy as np
import scipy.linalg.lapack as la
from disjoint_set import DisjointSet
from operator import itemgetter

import approximate_calculation
from approximate_calculation import spanning_edge_betweenness


#accuracy of the estimator; the cost grows as 1/EPSILON^2 (see approximate_calculation.py)
EPSILON = approximate_calculation.DEFAULT_EPSILON
#components up to this size are solved exactly instead of being sampled
EXACT_MAX_NODES = approximate_calculation.EXACT_MAX_NODES
#"auto", "direct" (sparse factorization) or "cg" (preconditioned conjugate gradients)
METHOD = "auto"


def calculate_aproximation(vgraph, matrix):
    #subtract degree matrix from laplacian matrix
    nbr_nodes = len(vgraph)
    for ind in range(0, nbr_nodes):
        matrix[ind][ind] = 0
    matrix[np.tril_indices(matrix.shape[0], -1)] = 0
    Laplacian = sp.sparse.csc_matrix(matrix)

    #get number of edges, to build incidence matrix
    nbr_edges = sp.sparse.csc_matrix.getnnz(Laplacian)
    edges = list(zip(*Laplacian.nonzero()))
    rows = np.array([row for row, _ in edges])
    columns = np.array([column for _, column in edges])

    #number of parallel edges between each pair of connected components (off-diagonal
    #entries of the Laplacian are minus that number), used as the weight of the pair
    multiplicity = -np.asarray(Laplacian[rows, columns]).ravel()
    scale = np.sqrt(multiplicity)

    #building the incidence matrix. Each row is an edge, to be in the correct shape for the multiplication
    #also building the adjacency matrix
    positions = np.arange(nbr_edges)
    IncMatrix = sp.sparse.csc_matrix(
        (np.concatenate([scale, -scale]),
         (np.concatenate([positions, positions]), np.concatenate([rows, columns]))),
        shape=(nbr_edges, nbr_nodes))
    AdjacencyMatrix = sp.sparse.csc_matrix(
        (np.concatenate([multiplicity, multiplicity]),
         (np.concatenate([rows, columns]), np.concatenate([columns, rows]))),
        shape=(nbr_nodes, nbr_nodes))

    return spanning_edge_betweenness(
        AdjacencyMatrix, IncMatrix, nbr_edges, edges, np.array(vgraph),
        epsilon=EPSILON, method=METHOD, exact_max_nodes=EXACT_MAX_NODES)





def seb_weighted(G):
    size = len(G.nodes())  
    edges = []
    for e in G.edges():
        edges.append([e[0],e[1],G[e[0]][e[1]]['weight']])
    edges = sorted(edges, key = itemgetter(2))
    nEdges = len(edges)
    current_weight = edges[0][2]

    ds = DisjointSet()
    mapsets = np.arange(size)
    mapaux = np.full(size, -1)
    vaux = []
    seb_values = {}
    temp_matrix = np.zeros((size, size))
    encoding = {}
    decoding = {}

    prev = 0
    nEdge = 0

    while(True):


        if(nEdge < nEdges and edges[nEdge][2] == current_weight): 
            
            u, v = edges[nEdge][0], edges[nEdge][1]
            if u not in vaux:
                vaux.append(u)
            if v not in vaux:
                vaux.append(v)

            #the edge's vertexes are transformed into the corresponding connected component values
            s = mapsets[u]
            d = mapsets[v]

            #correspondence between edge and cc
            encoding.update({(u,v): (s,d)})

            #correspondence between cc and edge. Seems redundant but later will be important for performance reasons
            #the pair is sorted so that both orientations of the same cc pair share an entry
            pair = (s,d) if s <= d else (d,s)
            if pair in decoding:
                decoding[pair] = decoding[pair] + [(u,v)]
            else:
                decoding[pair] = [(u,v)]


            #building the Laplacian matrix for this weight level's edges
            temp_matrix[s][d] += -1
            temp_matrix[d][s] += -1
            temp_matrix[s][s] += 1
            temp_matrix[d][d] += 1

            if(not ds.connected(u,v)):
                ds.union(u,v)
                
            nEdge += 1
            
        else:
            #give each vertex the corresponding connected component identifier
            mapid = 0
            for i in range(size):
                setid = ds.find(i)
                if mapaux[setid] == -1:
                    mapaux[setid] = mapid
                    mapaux[i] = mapid
                    mapid += 1
                else:
                    mapaux[i] = mapaux[setid]


            #create space for the connected components formed in the processed weight level
            calcdet = []
            for i in range(mapid):
                calcdet.append([])

            #vaux contains the edges that have been processed
            #mapset = mapaux from the previous iteration, i.e., the node is represented by the id of its connected component
            #keep in mind that no repeated connected component's id will be added, but there can be multiple edges between the same connected components
            for i in range(len(vaux)):
                if mapsets[vaux[i]] not in calcdet[mapaux[vaux[i]]]:
                    calcdet[mapaux[vaux[i]]].append(mapsets[vaux[i]])


            #edges whose endpoints already belong to the same connected component
            #do not appear in any of the contracted graphs: as in the exact version
            #(s == d) their spanning edge betweenness is 0
            for edge_uv, component_pair in encoding.items():
                if component_pair[0] == component_pair[1]:
                    seb_values[edge_uv] = 0

            #calculating the aproximate values for each connected component
            for i in range(len(calcdet)):
                if len(calcdet[i]) != 0 and len(calcdet[i]) != 1:
                    vgraph = calcdet[i].copy()
                    matrix = temp_matrix[vgraph, :] [:, vgraph]
                    cc_results = calculate_aproximation(vgraph, matrix)

                    #the results need to be matched to the original vertexes numbers, so the information can be correctly updated to the graph
                    #they go to a separate dict, as cc ids and vertex ids are both integers and their pairs can collide
                    results = {}
                    for tmp, value in cc_results.items():

                        #the code is not aware in which direction the edge is, so the cc pair is sorted before looking it up
                        result = tmp if tmp[0] <= tmp[1] else tmp[::-1]

                        #there can be multiple edges between the same connected components; the multiplicity is already
                        #accounted for in the weights, so the value returned is the one of each individual edge
                        for decode in decoding[result]:
                            results[decode] = value

                    #print("results", results)
                    seb_values.update(results)

            prev = nEdge
            if (nEdge >= nEdges):
                break

            #jump to the next weight present in the graph; weights need not be integers
            current_weight = edges[nEdge][2]
            temp_matrix = np.zeros((mapid, mapid))
            vaux = []
            encoding = {}
            decoding = {}
            mapsets = mapaux.copy()
            mapaux = np.full(size, -1)

    nx.set_edge_attributes(G, seb_values,'SEB')
    return seb_values
    


if __name__ == "__main__":
    #usage: python3 SEB_weighted_approximation.py <network_edgelist_name> [epsilon]
    if len(sys.argv) > 2:
        EPSILON = float(sys.argv[2])

    G = nx.read_weighted_edgelist(sys.argv[1], nodetype=int)

    print(seb_weighted(G))