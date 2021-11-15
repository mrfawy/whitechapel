import { getMincut } from "../features/mincutSlice";

const MincutState = function () {
  this.name = "MincutState";
  this.sourceNode = null;
  this.destNode = null;
  this.selectEndPoint = (node, dispatch) => {
    if (!this.sourceNode) {
      this.sourceNode = node;
    } else if (this.sourceNode && !this.destNode) {
      this.destNode = node;
      dispatch(
        getMincut({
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
};
export default MincutState;
