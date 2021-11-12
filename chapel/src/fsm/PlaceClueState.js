import { searchClueSpot } from "../features/gameSlice";
const PlaceClueState = function () {
  this.onSpotClick = (node, { dispatch, getState }) => {
    console.log("place clue state");
    dispatch(searchClueSpot({ spot: node.id }));
  };
};
export default PlaceClueState;
