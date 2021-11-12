import { getJackShortestPaths } from "../features/pathSlice";

function shortestPathState() {
  return {
    sourceNode: null,
    destNode: null,
    onSpotClick: (node) => {
      console.log("from shortestPathState");
      console.log(node);
      // store.dispatch(getJackShortestPaths({ source: node.id, target: "n36" }));
    },
    onCrossClick: (node) => {
      console.log("from shortestPathState");
      console.log(node);
    },
    onEdgeClick: (edge) => {
      console.log("from shortestPathState");
      console.log(edge);
    },
  };
}

export default shortestPathState;
