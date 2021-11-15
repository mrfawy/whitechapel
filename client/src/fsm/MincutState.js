import { getMincut } from "../features/mincutSlice";

const MincutState = function () {
  this.name = "MincutState";
  this.sourceNode = null;
  this.destNode = null;
  this.selectEndPoint = (node, dispatch) => {
    if (this.sourceNode) {
      this.destNode = node;
      dispatch(
        getMincut({
          source: this.sourceNode.id,
          target: this.destNode.id,
        })
      );
    }
  };
  this.onSpotClick = (node, { dispatch, getState }) => {
    this.sourceNode = node;
  };
  this.onSpotMouseEnter = (node, { dispatch, getState }) => {
    this.selectEndPoint(node, dispatch);
  };
};
export default MincutState;
