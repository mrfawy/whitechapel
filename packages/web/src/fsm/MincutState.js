import { setMincut } from "../features/mincutSlice";

const MincutState = function () {
  this.name = "MincutState";
  this.sourceNode = null;
  this.destNode = null;
  this.selectEndPoint = (node, dispatch, getState) => {
    const socket = getState().game.socket;
    if (this.sourceNode) {
      this.destNode = node;
      socket.on("mincut", (res) => {
        dispatch(setMincut(res));
      });
      socket.emit("mincut", this.sourceNode.id, this.destNode.id);
    }
  };
  this.onSpotClick = (node, { dispatch, getState }) => {
    this.sourceNode = node;
  };
  this.onSpotMouseEnter = (node, { dispatch, getState }) => {
    this.selectEndPoint(node, dispatch, getState);
  };
};
export default MincutState;
