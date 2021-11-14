import { searchEmptySpot } from "../features/gameSlice";
const SearchEmptySpotState = function () {
  this.name = "SearchEmptySpotState";
  this.onSpotClick = (node, { dispatch, getState }) => {
    dispatch(searchEmptySpot({ spot: node.id }));
  };
};
export default SearchEmptySpotState;
