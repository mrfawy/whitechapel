import React from "react";
import coach from "./images/oldcar.jpg";
import alley from "./images/alley.jpg";
import jack from "./images/jack.png";
import normalNight from "./images/normal-night.png";
import emptyNight from "./images/empty.jpg";

const nights = [
  { id: 1, visited: true, hasJack: false, wasCoach: true, wasAlley: false },
  { id: 2, visited: true, hasJack: false, wasCoach: false, wasAlley: true },
  { id: 3, visited: true, hasJack: false, wasCoach: false, wasAlley: false },
  { id: 4, visited: true, hasJack: false, wasCoach: false, wasAlley: false },
  { id: 5, visited: true, hasJack: false, wasCoach: false, wasAlley: false },
  { id: 4, visited: true, hasJack: false, wasCoach: true, wasAlley: true },
  { id: 5, visited: true, asJack: false, wasCoach: true, wasAlley: true },
  { id: 7, visited: true, hasJack: false, wasCoach: true, wasAlley: true },
  { id: 8, visited: true, hasJack: true, wasCoach: true, wasAlley: true },

  { id: 9, visited: false, hasJack: false, wasCoach: true, wasAlley: true },
  { id: 10, visited: false, hasJack: false, wasCoach: true, wasAlley: true },
  { id: 11, visited: false, hasJack: false, wasCoach: true, wasAlley: true },
  { id: 12, visited: false, hasJack: false, wasCoach: true, wasAlley: true },
  { id: 13, visited: false, hasJack: false, wasCoach: true, wasAlley: true },
  { id: 14, visited: false, hasJack: false, wasCoach: true, wasAlley: true },
  { id: 15, visited: false, hasJack: false, wasCoach: true, wasAlley: true },
  { id: 16, visited: false, hasJack: false, wasCoach: true, wasAlley: true },
  { id: 17, visited: false, hasJack: false, wasCoach: true, wasAlley: true },
  { id: 18, visited: false, hasJack: false, wasCoach: true, wasAlley: true },
  { id: 19, visited: false, hasJack: false, wasCoach: true, wasAlley: true },
  { id: 21, visited: false, hasJack: false, wasCoach: true, wasAlley: true },
  { id: 22, visited: false, hasJack: false, wasCoach: true, wasAlley: true },
  { id: 23, visited: false, hasJack: false, wasCoach: true, wasAlley: true },
  { id: 24, visited: false, hasJack: false, wasCoach: true, wasAlley: true },
  { id: 25, visited: false, hasJack: false, wasCoach: true, wasAlley: true },
];
const nightWidth = 50;
const margin = { top: 2, bottom: 2 };
const getImage = (night) => {
  if (!night.visited) {
    return emptyNight;
  }
  if (night.hasJack) {
    return jack;
  } else if (night.wasCoach) {
    return coach;
  } else if (night.wasAlley) {
    return alley;
  } else {
    return normalNight;
  }
};
function Night({ width, height }) {
  return (
    <div
      width={width}
      height={height}
      style={{
        display: "flex",
        justifyContent: "center",
      }}
    >
      {nights.map((n, i) => {
        return (
          <svg key={i}>
            <g>
              <circle
                cx={nightWidth / 2}
                cy={nightWidth / 2}
                fill="none"
                stroke="black"
                strokeWidth="2"
                r={nightWidth / 2 - margin.top}
              />
              <image
                key={i}
                href={getImage(n)}
                width={nightWidth}
                height={nightWidth}
                stroke="black"
                strokeWidth="2"
                clipPath="circle(40%)"
              >
                <title>{n.id}</title>
              </image>
            </g>
          </svg>
        );
      })}
    </div>
  );
}

export default Night;
