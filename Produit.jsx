import { useEffect, useMemo, useState } from 'react';
import { Link, useNavigate, useParams } from 'react-router-dom';
import Icon from '../components/Icon';
import PayoffScale from '../components/PayoffScale';
import ArticleRow from '../components/ArticleRow';
import Courbe from '../components/Courbe';
import { useData, useConfig } from '../DataContext';
import { pagerKey, pagersFor } from '../lib/pager';
import { inline, num, pct, pctShort, txt } from '../lib/format';
import { articlesPour, delaiPremierRappel, formuleLabel, frequenceProduit, periodeLabel, typeLabel } from '../lib/produit';

/** Une barriere en baisse depuis le strike : 0,5 -> "-50 %". */
const enBaisse = (level) => (level === null ? null : level === 1 ? pct(1, 0) : pctShort(level - 1));

/**
 * Champs de la fiche, par origine du produit. Un champ dont la valeur est
 * vide ou '-' n'est pas affiche : la fiche ne montre que ce que le classeur
 * sait de ce produit.
 */
function champsProduit(config) {
  return [
    ['Sous-jacent', (p) => inline(p.sjName)],
    ['Code', (p) => inline(p.sjRic)],
    ['Emetteur', (p) => inline(p.issuer)],
    ['Type', (p) => typeLabel(config, p.type)],
    ['Formule', (p) => formuleLabel(config, p.formulaType)],
    ['Recommandation', (p) => txt(p.reco)],
    ['Objectif de cours', (p) => inline(p.target)],
    ['Précision', (p) => txt(p.precision)],
    ['Payoff', (p) => txt(p.payoff)],
    ['Coupon annuel détaché', (p) => pctShort(p.couponDetache)],
    ['Coupon annuel versé au remboursement', (p) => pctShort(p.couponRembourse)],
    ['Frequence', (p) => frequenceProduit(config, p)],
    ['Upfront', (p) => pctShort(p.upfront)],
    ['Barriere de rappel', (p) => (p.barrierRecall === null ? null : pct(p.barrierRecall, 0))],
    ['Barriere de coupon', (p) => enBaisse(p.barrierCoupon)],
    ['Barriere de capital', (p) => enBaisse(p.barrierCapital)],
    // "Trimestre 4 (soit 1 an)" : la periode comme sur la carte, et le delai
    // en clair pour le client.
    ['Premier rappel possible', (p) => {
      const per = periodeLabel(config, p.recallsPerYear, p.firstRecall)
        .replace(/^(le |la |l['\u2019])/i, '');
      const titre = per ? per.charAt(0).toUpperCase() + per.slice(1) : '';
      const delai = delaiPremierRappel(p.firstRecall, p.recallsPerYear);
      if (titre && delai) return `${titre} (soit ${delai})`;
      return titre || delai || null;
    }],
    ['Degressivite par an', (p) => pctShort(p.degressivity)],
    ['Spot du sous-jacent', (p) => inline(p.spot)],
    ['Composition', (p) => txt(p.composition)],
    ['Secteur', (p) => p.sectors.join(', ')],
    ['Date de pricing', (p) => txt(p.datePricing)],
    ['Date de strike', (p) => txt(p.dateStrike)],
    ['Commentaire desk', (p) => txt(p.comment)],
  ];
}

/**
 * Fiche d'une action ou d'un indice de l'onglet RUN : avis ODDO BHF, consensus
 * Bloomberg, ratios, risque. Une valeur vide n'est pas affichee.
 */
function champsRun() {
  const paire = (v, s) => (v === null || v === undefined ? null
    : s === null || s === undefined ? num(v, 1) : `${num(v, 1)} / ${num(s, 1)}`);
  const prix = (p, v) => (v === null || v === undefined ? null : `${num(v, 2)} ${p.currency || ''}`.trim());
  return [
    ['Code Bloomberg', (p) => txt(p.ric)],
    ['ISIN', (p) => txt(p.isin)],
    ['Secteur', (p) => txt(p.sector)],
    ['Indice de référence', (p) => txt(p.indiceRef)],
    ['Dernier cours', (p) => prix(p, p.price)],
    ['Reco ODDO BHF', (p) => txt(p.reco)],
    ['Objectif ODDO BHF', (p) => prix(p, p.target)],
    ['Potentiel ODDO BHF', (p) => pctShort(p.potential)],
    ['Objectif consensus Bloomberg', (p) => prix(p, p.targetBloomberg)],
    ['Potentiel consensus', (p) => pctShort(p.potentialBloomberg)],
    ['Analystes Achat / Neutre / Vente', (p) => (p.buy === null ? null
      : `${pct(p.buy, 0)} / ${pct(p.hold, 0)} / ${pct(p.sell, 0)}${p.nbAnalystes ? ` (${p.nbAnalystes} analystes)` : ''}`)],
    ['Performance 1 mois', (p) => pctShort(p.perf1m)],
    ['Performance 1 an', (p) => pctShort(p.perf1y)],
    ['PE (valeur / secteur)', (p) => paire(p.pe, p.peSector)],
    ['P/B (valeur / secteur)', (p) => paire(p.pb, p.pbSector)],
    ['ROE 1Y Fwd (valeur / secteur)', (p) => paire(p.roe, p.roeSector)],
    ['Dette nette / EBITDA (valeur / secteur)', (p) => paire(p.leverage, p.leverageSector)],
    ['EV / EBITDA (valeur / secteur)', (p) => paire(p.evEbitda, p.evEbitdaSector)],
    ['Dividende', (p) => pctShort(p.dividend)],
    ['Volatilité historique', (p) => pctShort(p.vol)],
    ['Baisse max 10 ans', (p) => pctShort(p.maxDrawdown)],
    ['Hausse max 10 ans', (p) => pctShort(p.maxRally)],
    ['Plus bas / plus haut 10 ans', (p) => (p.min === null ? null : `${num(p.min, 2)} / ${num(p.max, 2)}`)],
    ['Données du', (p) => txt(p.datePricing)],
  ];
}

/** Courbe du cours d'une action de l'onglet RUN, chargee a l'ouverture de la fiche. */
function CourbeAction({ product }) {
  const { bridge } = useData();
  const [histo, setHisto] = useState(null);
  useEffect(() => {
    let actif = true;
    Promise.resolve(bridge.historiqueCours ? bridge.historiqueCours(product.id) : null)
      .then((h) => { if (actif) setHisto(h || { dates: [], valeurs: [] }); })
      .catch(() => { if (actif) setHisto({ dates: [], valeurs: [] }); });
    return () => { actif = false; };
  }, [bridge, product.id]);
  if (!histo) return <p className="courbe__vide">Chargement de l&apos;historique…</p>;
  if (!histo.valeurs.length) return null;
  return (
    <Courbe
      dates={histo.dates}
      valeurs={histo.valeurs}
      devise={product.currency}
      reference={product.target ?? product.targetBloomberg}
      referenceLabel={product.target !== null && product.target !== undefined ? 'Objectif ODDO BHF' : 'Objectif consensus'}
      periodes
    />
  );
}

function champsPricing() {
  return [
    ['Valeur', (p) => txt(p.name)],
    ['Secteur', (p) => txt(p.sector)],
    ['Reco Oddo / Bloomberg', (p) => txt(p.reco)],
    ['Potentiel', (p) => pctShort(p.potential)],
    ['Performance 1 an', (p) => pctShort(p.perf1y)],
    ['PE (valeur / secteur)', (p) => `${num(p.pe, 1)} / ${num(p.peSector, 1)}`],
    ['P/B (valeur / secteur)', (p) => `${num(p.pb, 1)} / ${num(p.pbSector, 1)}`],
    ['ROE 1Y Fwd (valeur / secteur)', (p) => `${num(p.roe, 1)} / ${num(p.roeSector, 1)}`],
    ['Dette nette/EBITDA (valeur / secteur)', (p) => `${num(p.leverage, 1)} / ${num(p.leverageSector, 1)}`],
    ['Baisse max 10 ans', (p) => pctShort(p.maxDrawdown)],
    ['Hausse max 10 ans', (p) => pctShort(p.maxRally)],
    ['Objectif de cours', (p) => num(p.target, 1)],
    ['Date de pricing', (p) => txt(p.datePricing)],
    ['Commentaire desk', (p) => txt(p.comment)],
  ];
}

const CHAMPS_VEILLE = [
  ['ISIN', (p) => txt(p.isin)],
  ['Emetteur', (p) => txt(p.issuer)],
  ['Type de produit', (p) => txt(p.productType)],
  ['Type de panier', (p) => txt(p.basketType)],
  ['Sous-jacent', (p) => txt(p.underlying)],
  ['Date d’emission', (p) => txt(p.issueDate)],
  ['Type de strike', (p) => txt(p.strikeType)],
  ['Barriere de capital', (p) => pctShort(p.capitalBarrier)],
  ['Mecanisme du produit', (p) => txt(p.mechanism)],
  ['Coupon p.a', (p) => (p.couponRate === null ? txt(p.coupon) : pctShort(p.couponRate))],
];

/** La page d'ou vient une fiche, selon son origine : le retour y ramene. */
function pageDe(product) {
  if (product.kind === 'pricing') return { to: '/pricings', label: 'Retour aux runs sur actions' };
  if (product.kind === 'run') return { to: '/runs', label: 'Retour aux runs sur indices' };
  if (product.kind === 'idee') return { to: '/idees', label: 'Retour aux idées de la semaine' };
  if (product.kind === 'veille') return { to: '/veille', label: 'Retour à la veille' };
  return { to: '/', label: "Retour à l'accueil" };
}

export default function Produit() {
  const { id } = useParams();
  const navigate = useNavigate();
  const { model, sendMail, pagerFiles, showDoc, config } = useData();
  const lLies = useConfig('produit.articlesLies', 'Pour aller plus loin');

  const product = useMemo(() => {
    const pools = [model.runs, model.idees || [], model.pricings, model.veille];
    for (const pool of pools) {
      const found = pool.find((item) => item.id === id);
      if (found) return found;
    }
    return null;
  }, [model, id]);

  if (!product) {
    return (
      <div className="state">
        <h2>Produit introuvable</h2>
        <p>Cette fiche n&rsquo;existe plus dans le classeur, ou la ligne a ete supprimee.</p>
        <div className="state__actions">
          <Link className="btn btn--primary" to="/">Retour a l&rsquo;accueil</Link>
        </div>
      </div>
    );
  }

  const estMasque = product.kind === 'run';
  const estPricing = product.kind === 'pricing';
  const pagers = estMasque ? pagersFor(pagerFiles, product) : [];
  const code = inline(product.sjRic || product.name || product.isin || product.underlying);
  // Le nom commercial en titre, comme sur les cartes.
  const nom = inline(product.productName);
  const heading = nom !== '-' ? nom : (inline(product.productName) !== '-' ? inline(product.productName) : code);
  const reference = nom !== '-' && code !== '-' && code !== heading ? code : '';
  const sousTitre = estMasque && inline(product.sjName) !== '-' && inline(product.sjName) !== heading
    ? inline(product.sjName) : (estPricing ? txt(product.sector) : '');

  const lies = articlesPour(model.articles,
    estMasque ? product.sectors : (estPricing ? product.articleSectors : []));

  const rendus = [];
  const pousse = (label, value) => {
    if (value === null || value === '-' || value === '- / -' || value === '') return;
    rendus.push([label, value]);
  };
  const estRun = estPricing && Boolean(product.ric);
  if (estRun) {
    product.formulas.forEach((f) => pousse(f.label, pctShort(f.rate)));
    champsRun().forEach(([label, get]) => pousse(label, get(product)));
  } else if (estPricing) {
    pousse('Valeur', txt(product.name));
    pousse('Secteur', txt(product.sector));
    // Les formules libres du classeur, en-tete repris mot pour mot.
    product.formulas.forEach((f) => pousse(f.label, pctShort(f.rate)));
    champsPricing().slice(2).forEach(([label, get]) => pousse(label, get(product)));
  } else {
    const fields = estMasque ? champsProduit(config) : CHAMPS_VEILLE;
    fields.forEach(([label, get]) => pousse(label, get(product)));
  }

  return (
    <>
      <div className="page__head">
        {/* Retour a la page d'ou l'on vient (avec ses filtres et sa
            position) ; ouverte directement, la fiche ramene a sa rubrique. */}
        <Link
          className="page__back"
          to={pageDe(product).to}
          onClick={(event) => {
            if (window.history.state && window.history.state.idx > 0) {
              event.preventDefault();
              navigate(-1);
            }
          }}
        >
          <Icon name="chevron" size={13} className="flip" />
          {window.history.state && window.history.state.idx > 0 ? 'Retour' : pageDe(product).label}
        </Link>
        <h1>{heading}</h1>
        {reference && <p className="fiche__reference num">{reference}</p>}
        {sousTitre && <p className="page__intro">{sousTitre}</p>}
      </div>

      <div className="fiche">
        <div>
          {estMasque && <PayoffScale product={product} />}
          {estRun && <CourbeAction product={product} />}
          <dl className="fiche__fields" style={estMasque ? { marginTop: 18 } : undefined}>
            {rendus.map(([label, value]) => (
              <div key={label}>
                <dt>{label}</dt>
                <dd className="num">{value}</dd>
              </div>
            ))}
          </dl>

          {lies.length > 0 && (
            <section className="fiche__articles">
              <h3 className="fiche__sidetitle">{lLies}</h3>
              <div className="rows">
                {/* L'article saura revenir sur cette fiche. */}
                {lies.map((article) => (
                  <ArticleRow
                    key={article.id}
                    article={article}
                    state={{ retour: { to: `/produit/${product.id}`, label: heading } }}
                  />
                ))}
              </div>
            </section>
          )}
        </div>

        <aside className="fiche__side">
          {estMasque && (
            <>
              <h3 className="fiche__sidetitle">Documents</h3>
              {pagers.length === 0 && (
                <p className="fiche__note">
                  Aucun pager trouve dans le dossier du classeur pour
                  {' '}<code>{pagerKey(product) || '-'}</code>.
                </p>
              )}
              {pagers.map((name) => (
                <button
                  key={name}
                  type="button"
                  className="btn btn--block"
                  style={{ marginBottom: 8 }}
                  onClick={(event) => showDoc(name, heading, event.currentTarget.getBoundingClientRect())}
                >
                  <Icon name="document" size={15} />
                  {name}
                </button>
              ))}

              <h3 className="fiche__sidetitle" style={{ marginTop: 26 }}>Contacter le desk</h3>
              <button
                type="button"
                className="btn btn--primary btn--block"
                onClick={() => sendMail(product, 'interest')}
              >
                Je suis interesse
              </button>
            </>
          )}
          {!estMasque && lies.length === 0 && (
            <p className="fiche__note">Toutes les informations disponibles sont sur cette fiche.</p>
          )}
        </aside>
      </div>
    </>
  );
}
