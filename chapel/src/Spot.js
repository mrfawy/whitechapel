import React from 'react'

const shadowOffset=10
const shadowColor='#00ff00'
function Spot({id,label,x,y,width}) {
    return (
<g transform={`translate(${x},${y})`}>
            <circle r={width/2} fill="blue" filter={`drop-shadow(0px 0px ${shadowOffset}px ${shadowColor})`}/>
            <text  dominant-baseline="middle" text-anchor="middle">{label}</text>
</g>

    )
}

export default Spot
