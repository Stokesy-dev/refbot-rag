"""Curated comparison questions and the source anchors used to verify their evidence."""
from src.editions import DEFAULT_EDITION, SECOND_EDITION

COMPARISONS = [
    ("keeper", "How long can a goalkeeper hold the ball in their hands?",
     [("6 seconds. An indirect free kick is awarded if the keeper exceeds the limit inside their penalty area.",
       108, "controls the ball with the hand/arm for more than six seconds"),
      ("8 seconds. A corner kick is awarded if the keeper exceeds the limit inside their penalty area.",
       113, "for more than eight seconds before releasing it")]),
    ("dropped-ball", "Who receives a dropped ball outside the penalty area if the last touch was also outside?",
     [("The referee drops it for a player from the team that last touched the ball, where it was last touched.",
       88, "last touched the ball at the position where it last touched"),
      ("It goes to the team that has or would have gained possession if the referee can tell. Otherwise it goes to the team that last touched it. The location is where play stopped.",
       92, "the team that has or would have gained possession")]),
    ("offside", "Can you be offside when receiving the ball directly from a throw-in?",
     [("No. Receiving the ball directly from a throw-in is exempt.",
       101, "a goal kick • a throw-in • a corner kick"),
      ("No. Receiving the ball directly from a throw-in is exempt.",
       105, "a goal kick • a throw-in • a corner kick")]),
]

COMPARISON_EDITIONS = (DEFAULT_EDITION, SECOND_EDITION)
