# whitechapel

a util to help playing board game Letters from Whitechapel

Draft:
- load board graph as adjacency list
    - for alleys , store a map of alley # and a list of node IDs of that alleys
- Mark starting node (the red )
- At each step generate a list of candidate paths (brute force for now)
    - for each candidate path add adjacent node
    - if jack plays an alley generate all paths for that alley  
    - if jack plays go through : NA ? prob rescore candidate paths
- search : 
    - if a search result in yellow :  check the index of this node in the path, remove all paths that doesn't include this node at this index
    - if empty : remove all paths that his this node 

- At the end of round get the tail of all candidate paths , it must contain the hideout


notes:
https://www.reddit.com/r/boardgames/comments/3e8sjo/what_are_your_tips_for_the_police_in_letters_from/

use graph editor : https://www.yworks.com/products/yed

check:
https://networkx.org/documentation/stable/reference/algorithms/generated/networkx.algorithms.simple_paths.shortest_simple_paths.html#networkx.algorithms.simple_paths.shortest_simple_paths

https://stackoverflow.com/questions/7034/graph-visualization-library-in-javascript
