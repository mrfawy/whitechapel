import { searchEmptySpot, searchClueSpot } from "../features/gameSlice";
import { advanceNight } from "../features/gameSlice";
import { changeCurrentState, JACK_TURN_STATE } from "./FSMSlice";
const SearchEmptySpotState = function () {
  this.name = "SearchEmptySpotState";
  this.clueMode = false;

  this.remainingSpots = 0;

  this.onStateEnter = () => {
    this.remainingSpots = 5; //todo get this value from all existinglsearchable police spots;
  };
  this.onSpotClick = (node, { dispatch, getState }) => {
    if (this.remainingSpots > 1) {
      this.remainingSpots--;
      if (this.clueMode) {
        dispatch(searchClueSpot({ spot: node.id }));
        this.clueMode = false;
      } else {
        dispatch(searchEmptySpot({ spot: node.id }));
      }
    } else {
      // no remainig spots
      dispatch(changeCurrentState(JACK_TURN_STATE));
    }
  };
  this.onButtonClick = ({ id, payload }, { dispatch, getState }) => {
    if (id.startsWith("btn-police")) {
      this.clueMode = true;
    }
  };
};
export default SearchEmptySpotState;
