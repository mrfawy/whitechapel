import {
  searchEmptySpot,
  searchClueSpot,
  setCurrentPoliceIdx,
  setHighlightedSpots,
  setHighlightedEdges,
} from "../features/gameSlice";
import { serverUrl } from "../config";
import { changeCurrentState, JACK_TURN_STATE } from "./FSMSlice";
const SearchSpotState = function () {
  this.name = "SearchEmptySpotState";
  this.policePositions = null;
  this.searched = [];
  this.searchableSpots = [];

  this.seenSpots = [];

  this.dispatch = null;
  this.startSearchPolice = () => {
    this.policePositions = this.getPolicePositions();
    const crossing = this.policePositions[this.searched.length].node;
    this.dispatch(setCurrentPoliceIdx(this.searched.length));
    fetch(serverUrl + "/adjacent/spot/" + crossing)
      .then((res) => res.json())
      .then((adjSpots) => {
        this.searchableSpots = adjSpots
          .filter(
            (n) => !this.getState().game.gameState.night.kills.includes(n)
          )
          .filter(
            (n) => !this.getState().game.gameState.night.clues.includes(n)
          )
          .filter((n) => !this.seenSpots.includes(n));
        this.updateHighlighting();
        //this poor police with nothing worth searching just skip
        if (this.searchableSpots.length == 0) {
          this.prepNextSearch();
        }
      });
  };

  // fetch every time, state switch is too fast to catch the last polic position!
  this.getPolicePositions = () => {
    return this.getState().game.gameState.night.current.police;
  };

  this.updateHighlighting = () => {
    this.dispatch(setHighlightedSpots(this.searchableSpots));
    this.dispatch(
      setHighlightedEdges(
        this.searchableSpots.map((s) => [
          this.policePositions[this.searched.length].node,
          s,
        ])
      )
    );
  };
  this.onStateEnter = ({ dispatch, getState }) => {
    console.log("entering search");
    this.dispatch = dispatch;
    this.getState = getState;
    this.startSearchPolice();
  };

  this.onStateExit = ({ dispatch, getState }) => {
    console.log("exiting search");
    this.searchableSpots = [];
    this.searched = [];
    // this.seenSpots = getState().game.
    this.updateHighlighting();
  };
  this.onSpotClick = (node, { dispatch, getState }) => {
    this.onSearch(node, false);
  };

  this.onSpotClick_ctrl = (node, { dispatch, getState }) => {
    this.onSearch(node, true);
  };
  this.onSearch = (node, isClue) => {
    if (
      this.searched.length < this.policePositions.length &&
      this.searchableSpots.includes(node.id)
    ) {
      if (isClue) {
        this.dispatch(searchClueSpot({ spot: node.id }));
        //end the current police turn
        this.searchableSpots = [];
      } else {
        this.dispatch(searchEmptySpot({ spot: node.id }));
      }
      this.searchableSpots = this.searchableSpots.filter((n) => n !== node.id);
      this.seenSpots.push(node.id);
      this.prepNextSearch();
    }
  };
  this.prepNextSearch = () => {
    this.updateHighlighting();
    // done with this police man
    if (this.searchableSpots.length === 0) {
      this.searched.push(this.policePositions[this.searched.length].id);
      if (this.searched.length === this.policePositions.length) {
        this.dispatch(changeCurrentState(JACK_TURN_STATE));
      } else {
        this.startSearchPolice();
      }
    }
  };
  this.onButtonClick = ({ id, payload }, { dispatch, getState }) => {
    if (id.startsWith("btn-police")) {
      this.clueMode = true;
    }
  };
};
export default SearchSpotState;
