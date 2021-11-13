import { searchEmptySpot } from "../features/gameSlice";
const SearchEmptySpotState = function () {
  this.onSpotClick = (node, { dispatch, getState }) => {
    dispatch(searchEmptySpot({ spot: node.id }));
  };
};
export default SearchEmptySpotState;
