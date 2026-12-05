// Pure, serializable game state for Viria. No functions, no classes — so it can be
// sent over the network unchanged when online multiplayer is added.

export type PlayerId = number; // index into state.players

export type PhaseName = 'attack' | 'transition' | 'production' | 'transmission' | 'superVirus';
export type BubblePhase = 'attack' | 'transition' | 'production' | 'transmission';
export const BUBBLES: BubblePhase[] = ['attack', 'transition', 'production', 'transmission'];

export type MutationAlloc = Record<BubblePhase, number>;

export type CardKind =
  // treatments (red, play immediately)
  | 'antibody' | 'rti' | 'protease' | 'auranofin' | 'ctl' | 'prep' | 'pep'
  // personal
  | 'rebound' | 'latency' | 'infection' | 'posAttack' | 'negAttack' | 'posProduction'
  | 'negProduction' | 'activation' | 'removeSuper' | 'protection' | 'superinfection'
  | 'takeover' | 'resistance' | 'directorBonus';

export interface Card { id: number; kind: CardKind }

export type ResistanceType = 'infected' | 'house' | 'latent';

export type SuperLocation = 'front' | 'infected' | 'productive';
export interface SuperVirus { id: number; location: SuperLocation; removedUntilDirector: PlayerId | null }

/** A permanent card lying face up in front of a player (or a target). */
export interface ActiveCard {
  card: Card;
  owner: PlayerId;          // who played it
  holder: PlayerId;         // in front of whom it lies (negative mutations: the victim)
  resistance?: { type: ResistanceType; viruses: number; paid: MutationAlloc };
  bonusTokens?: number;     // Director's Bonus
  superRef?: { player: PlayerId; superId: number }; // Remove Super Virus
}

export interface Player {
  id: PlayerId;
  name: string;
  color: string;            // css colour
  isBot: boolean;
  house: number;            // virus particles in the house (hidden from others)
  dcBlood: number;          // viruses on dendritic cells in blood
  dcLymph: number;          // viruses on dendritic cells in lymph node
  infected: number;         // infected T-cells
  productive: number;
  latent: number;
  transmitted: number;
  mutation: MutationAlloc;
  mutationPending: number;  // gained during production, placed at end of phase
  transitionNumber: number; // 1..20, 0 = not chosen yet
  hand: Card[];
  superViruses: SuperVirus[];
}

/** A card waiting for Protection reactions. */
export interface StackEntry {
  card: Card;
  player: PlayerId;
  args: CardArgs;
  /** Resistance Mutation: what was paid up front (refunded if nullified). */
  paid?: { viruses: number; mutation: MutationAlloc };
}

export interface CardArgs {
  targetPlayer?: PlayerId;
  /** Superinfection: number of viruses (1,3,6,10). */
  attackSize?: number;
  /** Virus Takeover: amounts per player. */
  takeover?: Record<number, number>;
  resistanceType?: ResistanceType;
  /** Remove Super Virus: owner + super id. */
  superId?: number;
  /** Protection against an already active permanent card. */
  activeCardId?: number;
}

export type Step =
  | { t: 'chooseTransitionNumber'; order: PlayerId[]; idx: number }
  | { t: 'placeMutation'; order: PlayerId[]; idx: number; reason: 'setup' | 'production' }
  /** Director has drawn; anyone may play cards; director picks a phase. */
  | { t: 'cardWindow'; humanReady: PlayerId[] }
  /** A card was played: ask players in turn whether to Protect it. */
  | { t: 'reaction'; order: PlayerId[]; idx: number }
  | { t: 'directorBonusOffer'; phase: PhaseName; order: PlayerId[]; idx: number; users: PlayerId[] }
  | {
      t: 'phaseTurn';
      phase: Exclude<PhaseName, 'transmission'>;
      order: PlayerId[];
      idx: number;
      actionsLeft: number;
      actionsUsed: number;
      bonusUsers: PlayerId[];
      /** Did this player already attack/produce (inhibitors: must do it at least once)? */
      didMain: boolean;
      /** Production: players who gained mutation points this phase. */
      gainedMutation: PlayerId[];
      /** Transition: roll awaiting a decision (free choice and/or director reroll). */
      pendingRoll: null | { roll: number; rerolled: boolean; options: ('productive' | 'latent')[] };
    }
  | {
      t: 'transmission';
      stage: 'secretBids' | 'directorBid' | 'secondOffer';
      bids: Record<number, number>;
      auction: 1 | 2;
    }
  | { t: 'gameOver'; winner: PlayerId };

export interface LogEntry {
  n: number;
  text: string;
  player?: PlayerId;
  dice?: number[];          // dice shown (for animation)
  kind?: 'info' | 'dice' | 'card' | 'phase' | 'win' | 'bad';
  /** Short symbolic form of the event for the UI (the text stays for the full log). */
  sym?: Sym[];
}

/** Icons the UI can draw in a symbolic log line. */
export type SymIcon =
  | 'virus' | 'infected' | 'productive' | 'latent' | 'transmitted' | 'super' | 'mutation'
  | 'dc' | 'lymph' | 'director' | 'card' | 'treatment' | 'die' | 'ok' | 'fail' | 'win';
/** One piece of a symbolic log line: an icon (with an optional number) or plain text. */
export type Sym = string | { i: SymIcon; n?: number | string };

/**
 * Rule variants. minimal: no personal cards / treatments. basis2011: the simplified version from the
 * 2011 manual (no transmission, no dendritic cells). original: the full 2011 rules.
 */
export type Variante = 'minimal' | 'basis2011' | 'original';
export const VARIANTEN: Variante[] = ['minimal', 'basis2011', 'original'];

export interface Settings { targetVP: number; tokensPerPlayer: number; variante?: Variante }

export interface GameState {
  version: 1;
  settings: Settings;
  players: Player[];
  deck: Card[];
  discard: Card[];
  active: ActiveCard[];       // permanent cards in play
  director: PlayerId;
  round: number;
  step: Step;
  /** Card stack waiting for reactions (bottom → top). */
  stack: StackEntry[];
  /** Step to return to after the reaction stack resolves. */
  resume: Step | null;
  /** Director drew a treatment → must draw again after it resolves. */
  drawAgain: boolean;
  /** Discard pile already reshuffled in this director turn (missing in old saves = no). */
  reshuffled?: boolean;
  rng: number;               // RNG state (hidden from clients)
  nextId: number;
  log: LogEntry[];
  lastPhase: PhaseName | null;
}

// ---------- actions ----------
export type Action =
  | { type: 'chooseTransitionNumber'; n: number }
  | { type: 'placeMutation'; alloc: MutationAlloc }
  | { type: 'playCard'; cardId: number; args: CardArgs }
  | { type: 'pass' }                                  // card window: "I'm done playing cards"
  | { type: 'react'; cardId: number | null }          // Protection or null (no)
  | { type: 'choosePhase'; phase: PhaseName }
  | { type: 'useDirectorBonus'; use: boolean }
  // phase actions
  | { type: 'attackDirect'; size: 1 | 3 | 6 | 10 }
  | { type: 'loadDC'; amount: 4 | 8 | 12 }
  | { type: 'moveDC' }
  | { type: 'attackLymph' }
  | { type: 'moveSuper' }
  | { type: 'transitionRoll' }
  | { type: 'transitionReroll' }
  | { type: 'transitionChoose'; to: 'productive' | 'latent' }
  | { type: 'produce' }
  | { type: 'focusMutation' }
  | { type: 'buildSuper'; build: boolean }
  | { type: 'endTurn' }
  | { type: 'bid'; amount: number }
  | { type: 'secondAuction'; yes: boolean };

export interface Decision {
  /** Players who may act right now. */
  players: PlayerId[];
  kind: Step['t'];
}
