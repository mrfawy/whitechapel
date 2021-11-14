import networkx as nx
import GraphLoader as gl
import GraphTraversal as gt
from treelib import Node, Tree

g = gl.calcJackGraph(gl.loadGraph())


def byTag(tree, tag):
    matches = list(tree.filter_nodes(lambda node: node.tag == tag))
    return list(map(lambda node: node.identifier, matches))
    # return [nid for nid, node in tree.nodes.items() if node.tag == tag]


def create():
    tree = Tree()
    root = tree.create_node("root", "root").identifier
    return tree


def appendToRoot(tree, node):
    tree.create_node(tag=node, parent=tree.root)


def moveNormalStep(tree: Tree, g, grandParentCheck=False):
    leaves = tree.leaves()
    for n in leaves:
        nextMoves = list(nx.neighbors(g, n.tag))
        for m in nextMoves:
            if grandParentCheck:
                grandParent = tree.parent(n.identifier)
                if grandParent.tag != m:
                    tree.create_node(tag=m, parent=n.identifier)
            else:
                # check if it's not in the path , only store simplePaths
                # possibleLoop = list(tree.rsearch(
                # n.identifier, lambda node: node.tag == m))
                # if not possibleLoop:
                tree.create_node(tag=m, parent=n.identifier)


def moveCoachStep(tree: Tree, g):
    #  coach doesn't make loops
    moveNormalStep(tree, g)
    moveNormalStep(tree, g, grandParentCheck=True)


def moveAlleyStep(tree, g):
    leaves = tree.leaves()
    for n in leaves:
        nextMoves = gt.findAlleyAdjacentSpots(g, n.tag)
        for m in nextMoves:
            # check if it's not in the path , only store simplePaths
            possibleLoop = list(tree.rsearch(
                n.identifier, lambda node: node.tag == m))
            if not possibleLoop:
                tree.create_node(tag=m, parent=n.identifier)


def calcNodeScore(tree, nodeId):
    nodes = byTag(tree, nodeId)
    total = 0
    for n in nodes:
        total += tree.subtree(n).size()
    return total


def calcCandidateScores(tree, graph):
    scores = [{"node": n, "score": calcNodeScore(
        tree, n)} for n in graph.nodes]
    scores = [x for x in scores if x["score"] > 0]

    return sorted(scores, key=lambda x: x['score'], reverse=True)


def searchSpotEmpty(tree, node):
    # remove all subtrees starting with that node
    for nid in byTag(tree, node):
        if tree.get_node(nid):
            tree.remove_node(nid)


def searchSpotClue(tree: Tree, node):
    # remove all paths from root to leaves which don't include node
    foundNodes = byTag(tree, node)
    allTreeNodes = list(tree.expand_tree(mode=Tree.WIDTH))
    for treeNode in allTreeNodes:
        if tree.contains(treeNode):
            subTree = Tree.subtree(tree, treeNode)
            found = False
            for nid in foundNodes:
                found = found or subTree.contains(nid)
            if not found:
                tree.remove_node(treeNode)


# tree = create(['n0'])
# moveNormalStep(tree, g)
# moveNormalStep(tree, g)
# moveNormalStep(tree, g)
# # moveNormalStep(tree, g)
# # AlleyStep(tree,g)

# searchSpotClue(tree, "n101")
# searchSpotEmpty(tree, "n3")
# tree.show()

# print(calcCandidateScores(tree, g))
