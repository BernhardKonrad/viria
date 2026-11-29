import type { CardKind, ResistanceType } from './types';

export interface CardDef {
  kind: CardKind;
  title: string;
  treatment: boolean;
  permanent: boolean;
  count: number;
  text: string;
  flavor?: string;
}

export const CARD_DEFS: Record<CardKind, CardDef> = {
  antibody: {
    kind: 'antibody', title: 'Antibody Immune Response', treatment: true, permanent: false, count: 1,
    flavor: 'Antibodies attach to all viruses, making it impossible for them to infect T-cells.',
    text: 'All virus particles of all players — in houses, on dendritic cells and in the lymph node — are removed. Super viruses are not affected.',
  },
  rti: {
    kind: 'rti', title: 'Reverse-Transcriptase Inhibitor', treatment: true, permanent: true, count: 1,
    flavor: 'Anti-retroviral drugs (partially) protect T-cells from being infected.',
    text: 'Covers the attack field until the next attack phase: no dendritic cells, everyone who can must attack at least once, −5 on every attack roll.',
  },
  protease: {
    kind: 'protease', title: 'Protease Inhibitor', treatment: true, permanent: true, count: 1,
    flavor: 'Anti-retroviral drugs render (some of) the new viruses non-infectious.',
    text: 'Covers the production field until the next production phase: everyone who can must produce at least once, −10 on every production roll. No "focus on mutation".',
  },
  auranofin: {
    kind: 'auranofin', title: 'Auranofin', treatment: true, permanent: false, count: 1,
    flavor: 'The drug auranofin can activate or even kill latent T-cells.',
    text: 'Every player rolls for one Latent T-cell: 1–4 it dies, 5–16 it becomes productive, 17–20 nothing happens.',
  },
  ctl: {
    kind: 'ctl', title: 'CTL Immune Response', treatment: true, permanent: false, count: 1,
    flavor: 'Cytotoxic T-cells can kill productive T-cells.',
    text: 'Every player rolls for one Productive T-cell: 1–13 it dies, 14–20 it survives.',
  },
  prep: {
    kind: 'prep', title: 'Pre-Exposure Prophylaxis', treatment: true, permanent: true, count: 1,
    flavor: 'Drugs taken before exposure can prevent a successful infection altogether.',
    text: 'Transmission cannot be chosen until the player who drew this card is director again.',
  },
  pep: {
    kind: 'pep', title: 'Post-Exposure Prophylaxis', treatment: true, permanent: false, count: 1,
    flavor: 'Drugs taken after exposure can clear an infection before it becomes persistent.',
    text: 'Every player rolls for one Transmitted Virus: 1–8 it is removed, 9–20 it stays.',
  },
  rebound: {
    kind: 'rebound', title: 'Personal Virus Rebound', treatment: false, permanent: false, count: 2,
    text: 'Add 5 virus particles from your supply to your house.',
  },
  latency: {
    kind: 'latency', title: 'Personal Latency', treatment: false, permanent: false, count: 3,
    text: 'One of your Infected T-cells becomes latent.',
  },
  infection: {
    kind: 'infection', title: 'Spontaneous Infection', treatment: false, permanent: false, count: 2,
    text: 'Add an Infected T-cell of your colour from your supply.',
  },
  posAttack: {
    kind: 'posAttack', title: 'Positive Attack Mutation', treatment: false, permanent: true, count: 2,
    text: '+1 on your dice in every attack phase.',
  },
  negAttack: {
    kind: 'negAttack', title: 'Negative Attack Mutation', treatment: false, permanent: true, count: 2,
    text: 'Choose a player: −1 on their dice in every attack phase.',
  },
  posProduction: {
    kind: 'posProduction', title: 'Positive Production Mutation', treatment: false, permanent: true, count: 2,
    text: '+2 on your dice in every production phase.',
  },
  negProduction: {
    kind: 'negProduction', title: 'Negative Production Mutation', treatment: false, permanent: true, count: 2,
    text: 'Choose a player: −2 on their dice in every production phase.',
  },
  activation: {
    kind: 'activation', title: 'Spontaneous Activation', treatment: false, permanent: false, count: 4,
    text: 'Move any Latent T-cell (any player) to the Productive T-cells.',
  },
  removeSuper: {
    kind: 'removeSuper', title: 'Remove Super Virus', treatment: false, permanent: true, count: 3,
    text: 'Remove any super virus from play (and its victory point) until you are director again.',
  },
  protection: {
    kind: 'protection', title: 'Protection', treatment: false, permanent: false, count: 5,
    text: 'Nullify any other personal card — including treatments and active permanent cards.',
  },
  superinfection: {
    kind: 'superinfection', title: 'Superinfection', treatment: false, permanent: false, count: 4,
    text: 'Attack another player\'s Infected T-cell with 1/3/6/10 viruses from your house (attack mutations count, no director bonus). On success it becomes yours.',
  },
  takeover: {
    kind: 'takeover', title: 'Virus Takeover', treatment: false, permanent: false, count: 4,
    text: 'Take a total of 4 virus particles from the houses of other players (name the amounts first — bad luck if they have fewer).',
  },
  resistance: {
    kind: 'resistance', title: 'Resistance Mutation', treatment: false, permanent: true, count: 3,
    text: 'Pay to make your strain resistant against negative actions on your Infected T-cells (2 MP + 3 V), viruses in your house (3 MP + 5 V) or Latent T-cells (4 MP + 7 V). Gain 1 victory point.',
  },
  directorBonus: {
    kind: 'directorBonus', title: "Director's Bonus", treatment: false, permanent: true, count: 3,
    text: 'Put 3 tokens on this card. Whenever a phase other than transmission is chosen, you may spend one to get the director\'s bonus too.',
  },
};

export const RESISTANCE_COST: Record<ResistanceType, { mutation: number; viruses: number }> = {
  infected: { mutation: 2, viruses: 3 },
  house: { mutation: 3, viruses: 5 },
  latent: { mutation: 4, viruses: 7 },
};

export const ALL_KINDS = Object.keys(CARD_DEFS) as CardKind[];
