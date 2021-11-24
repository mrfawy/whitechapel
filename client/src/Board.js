import React from "react";
import { TransformWrapper, TransformComponent } from "react-zoom-pan-pinch";
import Game from "./Game";
import bkground from "./images/large_orig.jpg";
import MoveLegend from "./MoveLegend";

function Board({ width, height, actionState, setActionState }) {
  return (
    <TransformWrapper
      initialScale={0.65}
      minScale={0.45}
      maxScale={2}
      centerZoomedOut={true}
      doubleClick={{ mode: "reset" }}
    >
      <TransformComponent wrapperStyle={{ width: width, height: height }}>
        <svg width={width * 4} height={height * 4} className="board-svg">
          <image href={bkground} preserveAspectRatio="none" opacity={1} />
          <Game />
          <MoveLegend />
        </svg>
      </TransformComponent>
    </TransformWrapper>
  );
}

export default Board;
