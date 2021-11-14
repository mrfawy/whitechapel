import React, { useState, useEffect } from "react";
import { useSelector, useDispatch } from "react-redux";
import boardViewImg from "../images/board-view.jpg";
import Button from "../Button";
import {
  showBoth,
  showJack,
  showPolice,
  getGraph,
  getGraphJack,
  getGraphPolice,
} from "../features/boardSlice";

function BoardView() {
  const dispatch = useDispatch();
  const [selectedView, setselectedView] = useState(0);
  const gameState = useSelector((state) => state.game.gameState);
  //3 views
  const onChangeBoardView = () => {
    if (selectedView < 2) {
      setselectedView(selectedView + 1);
    } else {
      setselectedView(0);
    }
  };
  useEffect(() => {
    dispatch(getGraph());
    dispatch(getGraphJack());
    dispatch(getGraphPolice());
  }, []);
  useEffect(() => {
    switch (selectedView) {
      case 0:
        dispatch(showBoth());
        break;
      case 1:
        dispatch(showJack());
        break;
      case 2:
        dispatch(showPolice());
        break;
    }
  }, [selectedView, gameState]);
  return (
    <div className="">
      <Button
        id="btn-board-view"
        imgUrl={boardViewImg}
        onClick={onChangeBoardView}
        width={40}
      />
    </div>
  );
}

export default BoardView;
