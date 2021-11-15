import { getShortestPaths } from "../features/pathSlice";

const ShortestPathState = function () {
  this.name = "ShortestPathState";
  this.sourceNode = null;
  this.destNode = null;
  this.selectEndPoint = (node, dispatch) => {
    if (!this.sourceNode) {
      this.sourceNode = node;
    } else if (this.sourceNode && !this.destNode) {
      this.destNode = node;
      dispatch(
        getShortestPaths({
          source: this.sourceNode.id,
          target: this.destNode.id,
        })
      );
      this.sourceNode = null;
      this.destNode = null;
    }
  };
  this.onSpotClick = (node, { dispatch, getState }) => {
    this.selectEndPoint(node, dispatch);
  };
  this.onCrossClick = (node, { dispatch, getState }) => {
    this.selectEndPoint(node, dispatch);
  };
};
export default ShortestPathState;
