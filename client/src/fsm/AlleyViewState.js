import { getAlley } from "../features/alleySlice";
const AlleyViewState = function () {
  this.name = "AlleyViewState";
  this.onSpotMouseEnter = (node, { dispatch, getState }) => {
    dispatch(getAlley({ spot: node.id }));
  };
};
export default AlleyViewState;
