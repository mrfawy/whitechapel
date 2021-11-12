import {
  getJackShortestPaths,
  getJackSimplePaths,
  prevPath,
  nextPath,
} from "../features/pathSlice";

const ShortestPathState = function () {
  this.sourceNode = null;
  this.destNode = null;
  this.onSpotClick = (node, { dispatch, getState }) => {
    console.log("inside state");
    console.log("source:" + this.sourceNode);
    console.log("dest:" + this.destNode);
    if (!this.sourceNode) {
      this.sourceNode = node;
    } else if (this.sourceNode && !this.destNode) {
      this.destNode = node;
      console.log("created path!");
      dispatch(
        getJackShortestPaths({
          source: this.sourceNode.id,
          target: this.destNode.id,
        })
      );
      this.sourceNode = null;
      this.destNode = null;
    }
  };
};
export default ShortestPathState;
