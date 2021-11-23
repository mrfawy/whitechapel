import {
  getShortestPaths,
  getJackSimplePaths,
  setSimplePaths,
  setShortestPaths,
} from "../features/pathSlice";

const ShortestPathState = function () {
  this.name = "ShortestPathState";
  this.sourceNode = null;
  this.destNode = null;
  this.selectEndPoint = (node, dispatch, getState, isSimplePath) => {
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

      const socket = getState().game.socket;
      socket.on("path/simple", (paths) => {
        dispatch(setSimplePaths(paths));
      });
      socket.on("path/shortest", (paths) => {
        dispatch(setShortestPaths(paths));
      });
      if (isSimplePath) {
        socket.emit("path/simple", this.sourceNode.id, this.destNode.id, 500);
      } else {
        socket.emit("path/shortest", this.sourceNode.id, this.destNode.id);
      }
      this.sourceNode = null;
      this.destNode = null;
    }
  };
  this.onSpotClick = (node, { dispatch, getState }) => {
    console.log("state onSpotClick");
    this.selectEndPoint(node, dispatch, getState, false);
  };
  this.onSpotClick_ctrl = (node, { dispatch, getState }) => {
    console.log("state onSpotClick_ctrl");

    this.selectEndPoint(node, dispatch, getState, true);
  };
  this.onCrossClick = (node, { dispatch, getState }) => {
    this.selectEndPoint(node, dispatch, getState, false);
  };
};
export default ShortestPathState;
