import { getShortestPaths, getJackSimplePaths } from "../features/pathSlice";

const ShortestPathState = function () {
  this.name = "ShortestPathState";
  this.sourceNode = null;
  this.destNode = null;
  this.selectEndPoint = (node, dispatch, isSimplePath) => {
    if (!this.sourceNode) {
      this.sourceNode = node;
    } else if (this.sourceNode && !this.destNode) {
      this.destNode = node;

      //if source is spot and dest is crossing then SWAP them, treat it as it must be from a police
      if (this.sourceNode.type === "spot" && this.destNode.type !== "spot") {
        let a = this.sourceNode;
        this.sourceNode = this.destNode;
        this.destNode = a;
      }

      console.log("before fetch");
      console.log(isSimplePath);
      if (isSimplePath) {
        dispatch(
          getJackSimplePaths({
            source: this.sourceNode.id,
            target: this.destNode.id,
            cutoff: 500,
          })
        );
      } else {
        dispatch(
          getShortestPaths({
            source: this.sourceNode.id,
            target: this.destNode.id,
          })
        );
      }
      this.sourceNode = null;
      this.destNode = null;
    }
  };
  this.onSpotClick = (node, { dispatch, getState }) => {
    console.log("state onSpotClick");
    this.selectEndPoint(node, dispatch, false);
  };
  this.onSpotClick_ctrl = (node, { dispatch, getState }) => {
    console.log("state onSpotClick_ctrl");

    this.selectEndPoint(node, dispatch, true);
  };
  this.onCrossClick = (node, { dispatch, getState }) => {
    this.selectEndPoint(node, dispatch, false);
  };
};
export default ShortestPathState;
