// Category-aware farm plans: concrete steps with a dollar cost and a time
// cost on every step, derived from the protocol's own snapshot fields (its
// category decides the actions, its chains decide the gas, its TVL scales
// the suggested deposit). Costs are stated assumptions, not quotes: gas is
// a typical per-transaction figure per chain tier, and the deposit is
// principal at risk, never counted as a cost.

export interface FarmInput {
  name: string;
  category: string | null;
  chains: string[];
  tvlUsd: number;
}

export interface FarmPlan {
  steps: string[];
  gasUsd: number; // total gas/fees across the plan's first month
  minutes: number; // total hands-on minutes across the plan's first month
  depositUsd: number; // suggested principal, at risk, not a cost
  chain: string; // cheapest chain the plan runs on
}

/** Typical all-in cost of one transaction, by chain. A planning assumption. */
const CHAIN_TX_USD: Record<string, number> = {
  Ethereum: 14,
  Bitcoin: 6,
  Solana: 0.05,
  Base: 0.4,
  Arbitrum: 0.5,
  Optimism: 0.4,
  Polygon: 0.2,
  BSC: 0.3,
  Avalanche: 0.6,
  Berachain: 0.8,
  Hyperliquid: 0.3,
  Monad: 0.3,
  Sui: 0.05,
  Aptos: 0.05,
  Tron: 1.5,
  Ton: 0.2,
  Near: 0.05,
  Sei: 0.1,
  Linea: 0.5,
  Scroll: 0.4,
  zkSync: 0.4,
  Mantle: 0.3,
  Blast: 0.4,
  Unichain: 0.3,
  Katana: 0.4,
  Plume: 0.3,
  Noble: 0.2,
  Cosmos: 0.2,
};
const DEFAULT_TX_USD = 1.2;

export function cheapestChain(chains: string[]): { chain: string; txUsd: number } {
  let best = chains[0] ?? 'Ethereum';
  let bestCost = CHAIN_TX_USD[best] ?? DEFAULT_TX_USD;
  for (const chain of chains) {
    const cost = CHAIN_TX_USD[chain] ?? DEFAULT_TX_USD;
    if (cost < bestCost) {
      best = chain;
      bestCost = cost;
    }
  }
  return { chain: best, txUsd: bestCost };
}

/** Suggested principal: visible against the pool, capped at sane retail size. */
export function suggestedDeposit(tvlUsd: number): number {
  const raw = tvlUsd * 0.000002;
  const capped = Math.min(10_000, Math.max(200, raw));
  return Math.round(capped / 50) * 50;
}

const money = (n: number): string =>
  n >= 100 ? `$${Math.round(n).toLocaleString('en-US')}` : `$${n.toFixed(2)}`;

interface Step {
  text: string;
  usd: number;
  minutes: number;
}

/** The core earning action per category family, as [verb phrase, tx count, minutes]. */
function coreAction(category: string | null, name: string, deposit: number, chain: string): Step[] {
  const dep = money(deposit);
  switch (category) {
    case 'Dexs':
      return [
        { text: `Swap ${dep} of stables into the two sides of ${name}'s deepest pool on ${chain} and add it as concentrated liquidity near the current price`, usd: 3, minutes: 20 },
        { text: `Trade through ${name} once a week (about ${money(deposit * 0.2)} a swap) so the wallet shows recurring volume, not one deposit`, usd: 4, minutes: 10 },
        { text: `Rebalance the range when price leaves it, and claim any fee or points balance monthly instead of letting it sit`, usd: 2, minutes: 15 },
      ];
    case 'Lending':
    case 'Uncollateralized Lending':
    case 'CDP Manager':
      return [
        { text: `Supply ${dep} of a major stablecoin or ETH to ${name} on ${chain} and leave it supplied; supplied balance is what points programs usually count`, usd: 2, minutes: 15 },
        { text: `Borrow about 30% against the supply and re-supply it once, so the wallet shows both sides of the market without leverage risk`, usd: 3, minutes: 15 },
        { text: `Check the health factor weekly and top up collateral if it falls under 1.6; never let a farm position get liquidated`, usd: 0, minutes: 20 },
      ];
    case 'Derivatives':
    case 'Options':
    case 'Options Vault':
    case 'Synthetics':
    case 'Interest Rate Derivatives':
      return [
        { text: `Deposit ${dep} of margin on ${name} (${chain}) and open a small hedged position, long and short legs sized to stay delta-neutral`, usd: 3, minutes: 25 },
        { text: `Trade ${money(deposit * 0.5)} of notional volume a week in a few tickets; volume and open interest are the usual scoring inputs`, usd: 4, minutes: 20 },
        { text: `Close or roll the hedge weekly and keep margin above 3x maintenance so funding moves cannot liquidate the account`, usd: 2, minutes: 15 },
      ];
    case 'Yield':
    case 'Yield Aggregator':
    case 'Leveraged Farming':
    case 'Farm':
    case 'Liquidity Manager':
    case 'Onchain Capital Allocator':
    case 'Risk Curators':
      return [
        { text: `Deposit ${dep} into ${name}'s flagship vault on ${chain}; vault shares held over time are the balance most allocators score`, usd: 2, minutes: 15 },
        { text: `Leave the deposit untouched for full weeks at a time and add a small top-up monthly, so the balance history reads as committed, not mercenary`, usd: 1, minutes: 10 },
        { text: `Read the vault's strategy and curator updates monthly; exit if the underlying venues or leverage change beyond your risk limit`, usd: 0, minutes: 20 },
      ];
    case 'Restaking':
    case 'Collateral Markets':
    case 'Staking Pool':
      return [
        { text: `Stake ${dep} of ETH or a liquid staking token through ${name} on ${chain} and delegate to an operator with a public track record`, usd: 2, minutes: 20 },
        { text: `Keep the stake delegated continuously; restaking points accrue per day staked, so gaps cost more than size differences`, usd: 0, minutes: 5 },
        { text: `Review slashing conditions and operator performance monthly, and undelegate early if the operator's risk profile changes`, usd: 1, minutes: 15 },
      ];
    case 'RWA':
    case 'CeDeFi':
    case 'Crypto Card Issuer':
      return [
        { text: `Complete ${name}'s onboarding and any identity check first; RWA venues gate deposits, and a verified account is itself a scarce credential`, usd: 0, minutes: 30 },
        { text: `Deposit ${dep} into ${name}'s yield product on ${chain} and hold through at least one full payout cycle`, usd: 2, minutes: 15 },
        { text: `Reinvest payouts rather than withdrawing, and keep records of every distribution for tax and for any future claim`, usd: 1, minutes: 10 },
      ];
    case 'CDP':
    case 'Dual-Token Stablecoin':
    case 'Algo-Stables':
    case 'Stablecoin Issuer':
    case 'Stablecoin Wrapper':
      return [
        { text: `Mint or buy ${dep} of ${name}'s stablecoin on ${chain} and hold it in the farming wallet; circulating supply held is the metric issuers reward`, usd: 2, minutes: 15 },
        { text: `Pair half of it into the deepest stable pool on a major DEX so the wallet also shows liquidity provision`, usd: 3, minutes: 20 },
        { text: `Watch the peg weekly; if it trades more than 2% under par for a day, exit first and ask questions after`, usd: 0, minutes: 15 },
      ];
    case 'Chain':
    case 'Payments':
      return [
        { text: `Bridge ${dep} onto ${name} and keep it there; bridged balance and time on chain are what chain-level programs measure`, usd: 3, minutes: 20 },
        { text: `Use two or three native apps on ${name} weekly (a swap, a lend, a mint) so activity spans the ecosystem, not one contract`, usd: 4, minutes: 20 },
        { text: `Delegate to a validator or join governance votes when they open; early governance participation is rarely retroactively farmable`, usd: 1, minutes: 15 },
      ];
    case 'Prediction Market':
      return [
        { text: `Fund a ${name} account with ${dep} on ${chain} and trade the highest-volume markets in small tickets`, usd: 3, minutes: 20 },
        { text: `Provide liquidity on both sides of one liquid market instead of only taking directional bets; maker volume usually scores separately`, usd: 3, minutes: 15 },
        { text: `Trade at least weekly and keep a simple log of volume and P&L so position sizing stays deliberate`, usd: 2, minutes: 20 },
      ];
    case 'Basis Trading':
      return [
        { text: `Deposit ${dep} into ${name}'s basis or funding-rate strategy on ${chain}; these vaults score balance-days like other allocators`, usd: 2, minutes: 15 },
        { text: `Hold through a full funding cycle and read the strategy's drawdown reports before adding more`, usd: 0, minutes: 15 },
        { text: `Add a monthly top-up and withdraw only on the strategy's stated schedule, not mid-cycle`, usd: 1, minutes: 10 },
      ];
    case 'Insurance':
      return [
        { text: `Deposit ${dep} into ${name}'s underwriting or cover pool on ${chain}, sized as money you can afford to see slashed`, usd: 2, minutes: 20 },
        { text: `Read exactly which risks the pool covers and the claim history before increasing size`, usd: 0, minutes: 20 },
        { text: `Keep the deposit in place across renewal cycles; tenure is the scarce input in insurance pools`, usd: 1, minutes: 10 },
      ];
    case 'Launchpad':
    case 'Indexes':
    case 'Token Locker':
    case 'Governance Incentives':
    case 'Privacy':
    case 'AI Agents':
    case 'Decentralized AI':
    case 'NFT Marketplace':
    case 'Reserve Currency':
    case 'DOR':
    case 'Collateral Management':
    default:
      return [
        { text: `Deposit or stake ${dep} in ${name}'s main product on ${chain} and keep the position open continuously`, usd: 2, minutes: 20 },
        { text: `Use the product's core action weekly (trade, mint, vote or claim) so the wallet shows recurring, human-paced activity`, usd: 3, minutes: 15 },
        { text: `Follow ${name}'s governance and points announcements monthly and act on any snapshot or registration window the week it opens`, usd: 0, minutes: 15 },
      ];
  }
}

export function farmPlan(input: FarmInput): FarmPlan {
  const { chain, txUsd } = cheapestChain(input.chains);
  const deposit = suggestedDeposit(input.tvlUsd);
  const steps: Step[] = [
    {
      text: `Use a fresh wallet kept only for farming, fund it on ${chain} (the cheapest of ${input.name}'s ${input.chains.length} chain${input.chains.length === 1 ? '' : 's'}), and keep a small gas buffer separate from the deposit`,
      usd: 2,
      minutes: 15,
    },
    ...coreAction(input.category, input.name, deposit, chain),
    {
      text: `Join ${input.name}'s Discord or forum and link the farming wallet anywhere it asks; community roles and linked wallets are common eligibility gates`,
      usd: 0,
      minutes: 15,
    },
    {
      text: `Calendar a monthly 15-minute review: balance, points if shown, and any claim or registration deadline; most missed airdrops are missed windows, not missed deposits`,
      usd: 0,
      minutes: 15,
    },
  ];
  // Step usd figures above are transaction counts; price them at the chain rate.
  const priced = steps.map((s) => ({ ...s, usd: s.usd * txUsd }));
  const rendered = priced.map(
    (s) => `${s.text} (about ${s.usd < 0.1 ? 'under $0.10' : money(s.usd)} in gas/fees, ${s.minutes} min).`,
  );
  return {
    steps: rendered,
    gasUsd: priced.reduce((a, s) => a + s.usd, 0),
    minutes: priced.reduce((a, s) => a + s.minutes, 0),
    depositUsd: deposit,
    chain,
  };
}
