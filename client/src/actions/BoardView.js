import React, { useState, useEffect } from "react";
import { useSelector, useDispatch } from "react-redux";
import boardViewImg from "../images/board-view.png";
import Button from "../Button";
import {
  showBoth,
  showJack,
  showPolice,
  setGraph,
  setGraphJack,
  setGraphPolice,
} from "../features/boardSlice";

function BoardView() {
  const dispatch = useDispatch();
  const [selectedView, setselectedView] = useState(0);
  const gameState = useSelector((state) => state.game.gameState);
  const socket = useSelector((state) => state.game.socket);

  if (socket != null) {
    socket.on("board", (res) => {
      dispatch(setGraph(res));
    });
    socket.on("board/jack", (res) => {
      dispatch(setGraphJack(res));
    });
    socket.on("board/police", (res) => {
      dispatch(setGraphPolice(res));
    });
  }
  //3 views
  const onChangeBoardView = () => {
    if (selectedView < 2) {
      setselectedView(selectedView + 1);
    } else {
      setselectedView(0);
    }
  };
  useEffect(() => {
    if (socket != null) {
      socket.emit("board");
      socket.emit("board/jack");
      socket.emit("board/police");
    }
  }, [gameState]);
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
      default:
        dispatch(showBoth());
    }
  }, [selectedView, gameState]);
  return (
    <div className="">
      <Button
        id="btn-board-view"
        imgUrl={boardViewImg}
        onClick={onChangeBoardView}
        tooltip="Switch Board view (both|jack|police)"
      />
    </div>
  );
}

export default BoardView;
