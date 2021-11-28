import React from "react";
import { TransformWrapper, TransformComponent } from "react-zoom-pan-pinch";
import Game from "./Game";
import bkground from "./images/large_orig.jpg";
import MoveLegend from "./MoveLegend";

function Board({ width, height, actionState, setActionState }) {
  const imgWidth = 2090;
  const imgHeight = 1410;
  return (
    <TransformWrapper
      initialScale={0.5}
      minScale={0.5}
      maxScale={2}
      centerZoomedOut={true}
      doubleClick={{ mode: "reset" }}
    >
      <TransformComponent wrapperStyle={{ width: width, height: height }}>
        <svg width={imgWidth} height={imgHeight} className="board-svg">
          <image
            href={bkground}
            preserveAspectRatio="none"
            opacity={1}
            width={imgWidth}
            height={imgHeight}
          />
          <Game />
          <MoveLegend />
        </svg>
      </TransformComponent>
    </TransformWrapper>
  );
}

export default Board;
