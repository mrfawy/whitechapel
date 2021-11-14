import { searchClueSpot } from "../features/gameSlice";
const PlaceClueState = function () {
  this.name = "PlaceClueState";
  this.onSpotClick = (node, { dispatch, getState }) => {
    dispatch(searchClueSpot({ spot: node.id }));
  };
};
export default PlaceClueState;
