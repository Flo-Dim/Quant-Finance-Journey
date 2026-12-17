'--- Rapport PowerPoint "produits structurés" généré depuis la feuille Report active (Report, Report2...) ---
'
' MODE D'EMPLOI
'   1. UNE SEULE FOIS : modifie la constante CHEMIN_MODELE_PPT juste en dessous (chemin complet de ttt.pptx).
'   2. Sur la feuille Report voulue, lance la macro GenererRapportPPT (bouton ou Alt+F8).
'   3. Excel demande uniquement dans quel dossier enregistrer le rapport, puis le crée et l'ouvre dans PowerPoint.
'
' CE QUE LA MACRO REMPLIT (le modèle n'est jamais modifié : on travaille sur une copie)
'   Le modèle PowerPoint est la référence du design : la macro REMPLIT ses formes (cartes, tableaux, barres, images
'   des graphiques) sans rien redessiner. Pour changer le look du rapport, modifie le modèle dans PowerPoint.
'   - Dates du modèle ("XX.XX.20XX", "xx/xx/20xx", "Décembre 2026", vraies dates...) : remplacées par la date du jour
'   - Synthèse (1/2) : chiffres clés, tableau du portefeuille, barrières, position des autocalls, notes
'   - Synthèse (2/2) : chaque graphique de la feuille prend la place d'une image d'exemple du modèle
'   - Portefeuille (i/N) : tableau du modèle rempli, 7 produits par page (pages ajoutées si besoin).
'     Les colonnes affichées sont choisies par les 1 / 0 de la ligne 28 de la feuille Report (B à AN) :
'     une colonne non choisie est retirée du tableau, une colonne choisie absente du modèle est ajoutée.
'   - Produits remboursés : feuille "Remb_" + nom du Report (total en première ligne), pages ajoutées si besoin
'   La date de l'en-tête "Produit au ..." du détail reste celle écrite dans Excel (titre de la colonne du nom).
'   Les autres textes du modèle (profil, disclaimers, glossaire, texte du bas...) ne sont jamais touchés.
'   Formes retrouvées par leur NOM : CarteChiffre1..6, TableauSynthese, TableauBarrieres, PosLabel/PosFond/PosBarre/
'   PosValeur 1..4 (dans des groupes), NotesSynthese, TableauRapport. Ne les renomme pas dans le modèle.
'
' Le code est autonome : tous les noms commencent par Rpt_ pour ne pas gêner les autres modules.

Option Explicit

' >>> A MODIFIER UNE FOIS : emplacement du modèle PowerPoint (ttt.pptx) partagé par les banquiers <<<
Private Const CHEMIN_MODELE_PPT As String = "\\serveur\partage\Modeles\ttt.pptx"

Private Const NOM_FEUILLE_CONFIG_RPT As String = "Config_Import"
Private Const LIGNE_ENTETE_RPT As Long = 30          ' ligne des titres de colonnes dans Report
Private Const PREMIERE_LIGNE_RPT As Long = 31        ' première ligne produit dans Report
Private Const MAX_PRODUITS_PAGE As Long = 7          ' produits max par diapo de détail (baisse ce chiffre si les pages sont trop chargées)
Private Const MAX_REMB_PAGE As Long = 10             ' lignes max par diapo "remboursés"
Private Const LIMITE_BAS As Single = 456             ' un tableau ne descend jamais plus bas (le texte du bas commence à 462 pt)
' Nombre de colonnes (de ... à ...) du tableau qui permet de reconnaître chaque diapo du modèle
Private Const COLS_SYNTHESE_MIN As Long = 6
Private Const COLS_SYNTHESE_MAX As Long = 9
Private Const COLS_REMB_MIN As Long = 11
Private Const COLS_REMB_MAX As Long = 13
Private Const COLS_DETAIL_MIN As Long = 14
Private Const COLS_DETAIL_MAX As Long = 20
' Interrupteurs de mise en forme du tableau "Portefeuille" (diapo détail) : True = actif, False = désactivé
Private Const COUPONS_EN_BLEU As Boolean = True      ' colonnes "Coupon Formule" et "Coupons Reçus" en bleu
Private Const CG_EN_VERT As Boolean = True           ' nom des produits Capital Garanti (description commençant par "(CG)") en vert
Private Const NB_COLONNES_LUES As Long = 80          ' on lit les titres de la ligne 30 jusqu'à cette colonne (CB)
Private Const LIGNE_CHOIX_COLONNES As Long = 28      ' ligne des 1 (affiché) et 0 (masqué) au-dessus des colonnes
' Colonnes repérées par leur TITRE (ligne 30), jamais par leur lettre : elles peuvent donc changer de place.
' Remplies par Rpt_RepererColonnes au début de la macro.
Private titresEntete(1 To 80) As String              ' titres de la ligne 30, en majuscules, sur une seule ligne
Private colIsin As Long                              ' colonne "ISIN" (écrit sous le nom du produit)
Private colNomC As Long                              ' colonne "NomProduit" (doublon du nom, jamais ajoutée en plus)
Private hauteurLigneModele As Single                  ' hauteur d'une ligne de données du tableau du modèle (réutilisée pour chaque page)
Private produitsCG As Object                            ' ISIN des produits Capital Garanti (rempli à la lecture des produits)
Private colNomProduit As Long                        ' colonne dont le titre est une date : le nom du produit, toujours en premier

Private Const COLONNE_DEBUT_CHOIX As Long = 2        ' B
Private Const COLONNE_FIN_CHOIX As Long = 40         ' AN
Private Const MAX_GRAPHIQUES As Long = 6             ' graphiques repris au maximum
Private Const ECART_GRAPHIQUES As Single = 10        ' espace entre deux graphiques
Private Const X_GAUCHE As Single = 46.2              ' marge gauche des contenus du modèle
Private Const LARGEUR_UTILE As Single = 864.6        ' largeur des contenus du modèle
Private Const Y_GRAPH As Single = 128                ' haut de la zone des graphiques (diapo synthèse 2/2)
Private Const H_GRAPH As Single = 330                ' hauteur de la zone des graphiques (fin à 458 pt, le texte du bas commence à 462)
Private Const RATIO_BLOC_GRAPHIQUE As Single = 2     ' forme d'un bloc : largeur / hauteur (2 = deux fois plus large que haut)


' --- Couleurs de la charte du modèle ---
Private Function Rpt_VertFonce() As Long
    Rpt_VertFonce = RGB(0, 60, 60)
End Function
Private Function Rpt_VertTexte() As Long
    Rpt_VertTexte = RGB(85, 161, 133)
End Function
Private Function Rpt_Bleu() As Long
    Rpt_Bleu = RGB(31, 78, 160)                           ' bleu des coupons (change les 3 chiffres pour un autre bleu)
End Function
Private Function Rpt_Rouge() As Long
    Rpt_Rouge = RGB(192, 0, 0)
End Function

'======================================================================
' 1) POINT D'ENTREE
'======================================================================

Sub GenererRapportPPT()

    Dim ws As Worksheet
    Dim cheminModele As String, dossier As String, cheminSortie As String
    Dim dateClose As Date
    Dim lignesProduits As Collection, lignesRemb As Collection
    Dim entetesRemb As Variant
    Dim colsMasquees(1 To 60) As Boolean
    Dim colonnesTouchees As Boolean, etatSauve As Boolean
    Dim calcAvant As Long, evtAvant As Boolean
    Dim i As Long
    Dim pptApp As Object, pres As Object
    Dim sldSynth As Object, sldGraph As Object, sldDetail As Object, sldRemb As Object
    Dim pagesDetail As Collection, pagesRemb As Collection
    Dim entetesDetail As Variant
    Dim dateJour As Date
    Dim k As Long
    Dim etape As String
    Dim resumeRapport As String
    Dim debut As Single

    If TypeName(ActiveSheet) <> "Worksheet" Then
        MsgBox "Active d'abord la feuille Report à utiliser.", vbExclamation
        Exit Sub
    End If
    Set ws = ActiveSheet

    If Not Rpt_FeuilleValide(ws) Then Exit Sub

    If VarType(ws.Cells(LIGNE_ENTETE_RPT, colNomProduit).Value) = vbDate Then
        dateClose = CDate(ws.Cells(LIGNE_ENTETE_RPT, colNomProduit).Value)
    Else
        dateClose = Date
    End If

    ' --- Emplacements : modèle (fixe) puis dossier de sortie (la seule question posée) ---
    cheminModele = Rpt_CheminModele()
    If cheminModele = "" Then Exit Sub

    dossier = Rpt_ChoisirDossier()
    If dossier = "" Then Exit Sub

    cheminSortie = dossier & "\Rapport_Produits_Structures_" & Rpt_NomPropre(ws.Name) & "_" & Format(dateClose, "yyyy-mm-dd") & ".pptx"
    If Dir(cheminSortie) <> "" Then
        cheminSortie = dossier & "\Rapport_Produits_Structures_" & Rpt_NomPropre(ws.Name) & "_" & Format(dateClose, "yyyy-mm-dd") & "_" & Format(Now, "hhnn") & ".pptx"
    End If

    debut = Timer
    dateJour = dateClose                                  ' toutes les dates du rapport = date de "Produit au dd/mm/yyyy" (Excel)
    On Error GoTo Erreur

    ' --- Accélération : pas de rafraîchissement d'écran, pas de recalcul ni d'événements pendant la macro ---
    calcAvant = Application.Calculation
    evtAvant = Application.EnableEvents
    etatSauve = True
    Application.ScreenUpdating = False
    Application.EnableEvents = False
    Application.Calculation = xlCalculationManual

    ' --- Colonnes masquées : on les affiche le temps de la lecture, puis on remet comme avant ---
    etape = "lecture de la feuille"
    For i = 1 To 60
        colsMasquees(i) = ws.Columns(i).Hidden
    Next i
    colonnesTouchees = True
    On Error Resume Next
    ws.Range("A:BH").EntireColumn.Hidden = False
    On Error GoTo Erreur

    Application.StatusBar = "Rapport PPT : lecture de la feuille " & ws.Name & "..."
    Set lignesProduits = Rpt_LireProduits(ws, dateClose, entetesDetail)
    If lignesProduits.Count = 0 Then
        MsgBox "Aucun produit trouvé à partir de la ligne " & PREMIERE_LIGNE_RPT & " (colonne B = ISIN).", vbExclamation
        GoTo Fin
    End If
    Set lignesRemb = Rpt_LireRembourses(ws, entetesRemb)

    ' --- Copie du modèle puis ouverture dans PowerPoint (fenêtre masquée = beaucoup plus rapide) ---
    etape = "copie du modèle"
    Application.StatusBar = "Rapport PPT : copie du modèle..."
    On Error Resume Next
    FileCopy cheminModele, cheminSortie
    If Err.Number <> 0 Then
        MsgBox "Impossible de copier le modèle (ferme-le s'il est ouvert, vérifie le dossier de sortie) :" & vbCrLf & Err.Description, vbCritical
        On Error GoTo Erreur
        GoTo Fin
    End If
    On Error GoTo Erreur

    etape = "ouverture de PowerPoint"
    Set pptApp = CreateObject("PowerPoint.Application")
    Set pres = pptApp.Presentations.Open(cheminSortie, False, False, False)   ' ni lecture seule, ni sans titre, SANS fenêtre

    ' Diapos repérées par le nombre de colonnes de leur tableau (une fourchette, pour accepter les variantes du modèle)
    Set sldSynth = Rpt_DiapoAvecTableau(pres, COLS_SYNTHESE_MIN, COLS_SYNTHESE_MAX)
    Set sldGraph = Rpt_DiapoAvecGraphiques(pres)
    Set sldDetail = Rpt_DiapoAvecTableau(pres, COLS_DETAIL_MIN, COLS_DETAIL_MAX)
    Set sldRemb = Rpt_DiapoAvecTableau(pres, COLS_REMB_MIN, COLS_REMB_MAX)
    If sldDetail Is Nothing Then
        MsgBox "Ce modèle n'est pas reconnu : la diapo ""Portefeuille"" (tableau de " & COLS_DETAIL_MIN & " à " & COLS_DETAIL_MAX & _
               " colonnes) est introuvable." & vbCrLf & cheminModele & vbCrLf & vbCrLf & _
               "Tableaux trouvés dans le modèle (diapo : nombre de colonnes) :" & vbCrLf & Rpt_ListeTableaux(pres), vbCritical
        pres.Saved = True
        pres.Close
        GoTo Fin
    End If

    ' Les autres pages d'exemple du détail (même type de tableau) sont retirées : les pages sont refaites
    For k = pres.Slides.Count To 1 Step -1
        If pres.Slides(k).SlideIndex <> sldDetail.SlideIndex Then
            If Not Rpt_TableauNb(pres.Slides(k), COLS_DETAIL_MIN, COLS_DETAIL_MAX) Is Nothing Then pres.Slides(k).Delete
        End If
    Next k

    etape = "mise à jour des dates"
    Application.StatusBar = "Rapport PPT : dates..."
    Rpt_MettreAJourDates pres, dateJour

    If Not sldSynth Is Nothing Then
        etape = "synthèse"
        Application.StatusBar = "Rapport PPT : synthèse..."
        Rpt_RemplirSynthese sldSynth, ws
    End If

    If Not sldGraph Is Nothing Then
        etape = "graphiques"
        Application.StatusBar = "Rapport PPT : graphiques..."
        Rpt_RemplirGraphiques sldGraph, ws
    End If

    etape = "détail des produits"
    Application.StatusBar = "Rapport PPT : détail des produits..."
    Set pagesDetail = Rpt_Paginer(sldDetail, entetesDetail, lignesProduits, MAX_PRODUITS_PAGE, "DETAIL", dateJour)

    If Not sldRemb Is Nothing Then
        etape = "produits remboursés"
        Application.StatusBar = "Rapport PPT : produits remboursés..."
        If lignesRemb Is Nothing Then
            sldRemb.Delete                                  ' aucun remboursement : pas de diapo
        Else
            Set pagesRemb = Rpt_Paginer(sldRemb, entetesRemb, lignesRemb, MAX_REMB_PAGE, "REMB", dateJour)
        End If
    End If

    etape = "enregistrement"
    pres.Save
    On Error Resume Next
    pptApp.Visible = True
    pres.NewWindow                                          ' la fenêtre n'est ouverte qu'à la fin
    pres.Windows(1).Activate
    On Error GoTo Erreur
    Application.StatusBar = False

    ' (pas de IIf ici : il évalue les deux côtés, donc plante quand il n'y a aucun remboursement)
    resumeRapport = lignesProduits.Count & " produit(s) sur " & pagesDetail.Count & " page(s)"
    If Not lignesRemb Is Nothing Then resumeRapport = resumeRapport & ", " & (lignesRemb.Count - 1) & " remboursement(s)"
    MsgBox "Rapport généré en " & Format(Timer - debut, "0") & " s et ouvert dans PowerPoint :" & vbCrLf & cheminSortie & vbCrLf & vbCrLf & resumeRapport, vbInformation

Fin:
    On Error Resume Next
    If colonnesTouchees Then
        For i = 1 To 60
            ws.Columns(i).Hidden = colsMasquees(i)
        Next i
    End If
    If etatSauve Then
        Application.Calculation = calcAvant
        Application.EnableEvents = evtAvant
    End If
    Application.StatusBar = False
    Application.ScreenUpdating = True
    ws.Activate
    Exit Sub

Erreur:
    MsgBox "Erreur pendant l'étape """ & etape & """ :" & vbCrLf & Err.Description, vbCritical
    On Error Resume Next
    If Not pres Is Nothing Then
        pres.Saved = True
        pres.Close
    End If
    Resume Fin

End Sub

' Première diapo qui contient un tableau de minCols à maxCols colonnes (Nothing sinon)
Private Function Rpt_DiapoAvecTableau(pres As Object, minCols As Long, maxCols As Long) As Object
    Dim sld As Object
    Dim shp As Object

    For Each sld In pres.Slides
        Set shp = Rpt_TableauNb(sld, minCols, maxCols)
        If Not shp Is Nothing Then
            Set Rpt_DiapoAvecTableau = sld
            Exit Function
        End If
    Next sld
End Function

' Premier tableau de la diapo qui a de minCols à maxCols colonnes (Nothing sinon)
Private Function Rpt_TableauNb(sld As Object, minCols As Long, maxCols As Long) As Object
    Dim shp As Object

    For Each shp In sld.Shapes
        If shp.HasTable And shp.Top >= 0 And shp.Left >= 0 Then          ' pas les tableaux de référence placés hors diapo
            If shp.Table.Columns.Count >= minCols And shp.Table.Columns.Count <= maxCols Then
                Set Rpt_TableauNb = shp
                Exit Function
            End If
        End If
    Next shp
End Function

' Liste "diapo 4 : 6 colonnes" de tous les tableaux du modèle (sert au message d'erreur quand le modèle n'est pas reconnu)
Private Function Rpt_ListeTableaux(pres As Object) As String
    Dim sld As Object
    Dim shp As Object
    Dim texte As String

    For Each sld In pres.Slides
        For Each shp In sld.Shapes
            If shp.HasTable Then texte = texte & "diapo " & sld.SlideIndex & " : " & shp.Table.Columns.Count & " colonnes" & vbCrLf
        Next shp
    Next sld
    If texte = "" Then texte = "aucun tableau"
    Rpt_ListeTableaux = texte
End Function

' Première diapo qui porte au moins 2 graphiques ou images d'exemple dans sa zone centrale (diapo "Synthèse 2/2")
Private Function Rpt_DiapoAvecGraphiques(pres As Object) As Object
    Dim sld As Object
    Dim shp As Object
    Dim n As Long

    For Each sld In pres.Slides
        n = 0
        For Each shp In sld.Shapes
            If shp.HasChart Then
                n = n + 1
            ElseIf shp.Type = 13 Then                     ' image d'exemple
                If shp.Top >= 126 And shp.Top < 460 Then n = n + 1
            End If
        Next shp
        If n >= 2 Then
            Set Rpt_DiapoAvecGraphiques = sld
            Exit Function
        End If
    Next sld
End Function

'======================================================================
' 2) VERIFICATIONS ET PARAMETRES
'======================================================================

' La feuille active doit ressembler à un Report : on cherche les titres de la ligne 30 (peu importe leur colonne)
Private Function Rpt_FeuilleValide(ws As Worksheet) As Boolean
    Dim manque As String

    Rpt_RepererColonnes ws

    If colIsin = 0 Then manque = manque & "  - un titre ""ISIN"" en ligne " & LIGNE_ENTETE_RPT & vbCrLf
    If colNomProduit = 0 Then manque = manque & "  - une colonne dont le titre est une date (le nom du produit) en ligne " & LIGNE_ENTETE_RPT & vbCrLf
    If Rpt_TrouverTitre("SOUS") = 0 Then manque = manque & "  - un titre ""Sous-Jacent"" en ligne " & LIGNE_ENTETE_RPT & vbCrLf
    If Rpt_TrouverTitre("MATURITÉ") = 0 Then manque = manque & "  - un titre ""Maturité Max"" en ligne " & LIGNE_ENTETE_RPT & vbCrLf

    If manque <> "" Then
        MsgBox "La feuille """ & ws.Name & """ n'a pas la structure d'un Report. Il manque :" & vbCrLf & manque, vbExclamation
        Rpt_FeuilleValide = False
    Else
        Rpt_FeuilleValide = True
    End If
End Function

' Lit les titres de la ligne 30 une seule fois et repère les colonnes ISIN, NomProduit et nom du produit (titre = date)
Private Sub Rpt_RepererColonnes(ws As Worksheet)
    Dim c As Long

    colIsin = 0
    colNomC = 0
    colNomProduit = 0
    For c = 1 To NB_COLONNES_LUES
        titresEntete(c) = UCase(Rpt_Nettoyer(Rpt_Texte(ws.Cells(LIGNE_ENTETE_RPT, c))))
        If colNomProduit = 0 Then
            If VarType(ws.Cells(LIGNE_ENTETE_RPT, c).Value) = vbDate Then colNomProduit = c
        End If
        If colIsin = 0 And titresEntete(c) = "ISIN" Then colIsin = c
        If colNomC = 0 And titresEntete(c) = "NOMPRODUIT" Then colNomC = c
    Next c
End Sub

' Numéro de la première colonne dont le titre commence par "debut" (0 si absente)
Private Function Rpt_TrouverTitre(ByVal debut As String) As Long
    Dim c As Long
    Dim d As String

    d = UCase(debut)
    For c = 1 To NB_COLONNES_LUES
        If Left(titresEntete(c), Len(d)) = d Then
            Rpt_TrouverTitre = c
            Exit Function
        End If
    Next c
End Function

' Chemin du modèle : la constante CHEMIN_MODELE_PPT ; sinon le chemin mémorisé dans Config_Import ;
' sinon (modèle déplacé) on demande une fois le fichier et on le mémorise.
Private Function Rpt_CheminModele() As String
    Dim chemin As String
    Dim choix As Variant

    If Rpt_FichierExiste(CHEMIN_MODELE_PPT) Then
        Rpt_CheminModele = CHEMIN_MODELE_PPT
        Exit Function
    End If

    chemin = Rpt_LireParam("CHEMIN_MODELE_PPT")
    If chemin <> "" Then
        If Rpt_FichierExiste(chemin) Then
            Rpt_CheminModele = chemin
            Exit Function
        End If
    End If

    MsgBox "Le modèle PowerPoint est introuvable à l'emplacement prévu dans la macro :" & vbCrLf & CHEMIN_MODELE_PPT & vbCrLf & vbCrLf & _
           "Sélectionne le fichier ttt.pptx (son emplacement sera mémorisé dans " & NOM_FEUILLE_CONFIG_RPT & ")." & vbCrLf & _
           "Pour ne plus voir ce message, corrige la constante CHEMIN_MODELE_PPT en haut du module.", vbInformation
    choix = Application.GetOpenFilename("Présentation PowerPoint (*.pptx),*.pptx", , "Choisir le modèle de rapport")
    If VarType(choix) = vbBoolean Then Exit Function    ' annulé

    Rpt_EcrireParam "CHEMIN_MODELE_PPT", CStr(choix)
    Rpt_CheminModele = CStr(choix)
End Function

Private Function Rpt_FichierExiste(chemin As String) As Boolean
    On Error Resume Next
    If chemin <> "" Then Rpt_FichierExiste = (Dir(chemin) <> "")
    If Err.Number <> 0 Then Rpt_FichierExiste = False
    On Error GoTo 0
End Function

' Dossier où enregistrer le rapport (le dernier dossier utilisé est proposé)
Private Function Rpt_ChoisirDossier() As String
    Dim dernier As String

    dernier = Rpt_LireParam("DOSSIER_RAPPORT_PPT")

    With Application.FileDialog(4)                       ' 4 = sélecteur de dossier
        .Title = "Dans quel dossier enregistrer le rapport PowerPoint ?"
        .AllowMultiSelect = False
        If dernier <> "" Then .InitialFileName = dernier & "\"
        If .Show <> -1 Then Exit Function                ' annulé
        Rpt_ChoisirDossier = .SelectedItems(1)
    End With

    Rpt_EcrireParam "DOSSIER_RAPPORT_PPT", Rpt_ChoisirDossier
End Function

Private Function Rpt_LireParam(nom As String) As String
    Dim wsC As Worksheet
    Dim i As Long, derniere As Long

    On Error Resume Next
    Set wsC = ThisWorkbook.Worksheets(NOM_FEUILLE_CONFIG_RPT)
    On Error GoTo 0
    If wsC Is Nothing Then Exit Function

    derniere = wsC.Cells(wsC.Rows.Count, "E").End(xlUp).Row
    For i = 2 To derniere
        If UCase(Rpt_Texte(wsC.Cells(i, "E"))) = UCase(nom) Then
            Rpt_LireParam = Rpt_Texte(wsC.Cells(i, "F"))
            Exit Function
        End If
    Next i
End Function

Private Sub Rpt_EcrireParam(nom As String, valeur As String)
    Dim wsC As Worksheet
    Dim i As Long, derniere As Long

    On Error Resume Next
    Set wsC = ThisWorkbook.Worksheets(NOM_FEUILLE_CONFIG_RPT)
    On Error GoTo 0

    If wsC Is Nothing Then
        Set wsC = ThisWorkbook.Worksheets.Add(After:=ThisWorkbook.Worksheets(ThisWorkbook.Worksheets.Count))
        wsC.Name = NOM_FEUILLE_CONFIG_RPT
        wsC.Range("E1:F1").Value = Array("Paramètre", "Valeur")
    End If

    derniere = wsC.Cells(wsC.Rows.Count, "E").End(xlUp).Row
    For i = 2 To derniere
        If UCase(Rpt_Texte(wsC.Cells(i, "E"))) = UCase(nom) Then
            wsC.Cells(i, "F").Value = valeur
            Exit Sub
        End If
    Next i

    wsC.Cells(derniere + 1, "E").Value = nom
    wsC.Cells(derniere + 1, "F").Value = valeur
End Sub

' Nom de feuille utilisable dans un nom de fichier
Private Function Rpt_NomPropre(nom As String) As String
    Dim c As Variant
    Rpt_NomPropre = nom
    For Each c In Array("\", "/", ":", "*", "?", """", "<", ">", "|", " ")
        Rpt_NomPropre = Replace(Rpt_NomPropre, CStr(c), "")
    Next c
End Function

'======================================================================
' 3) LECTURE DES DONNEES EXCEL
'======================================================================

' Texte tel qu'affiché dans la cellule (gère erreurs Excel et colonnes trop étroites "####")
Private Function Rpt_Texte(rng As Range) As String
    Dim v As Variant
    Dim t As String

    If IsError(rng.Value) Then Exit Function
    v = rng.Value
    If IsEmpty(v) Then Exit Function

    t = Trim(rng.Text)
    If Left(t, 1) = "#" Then                              ' colonne Excel trop étroite : on refait l'affichage
        On Error Resume Next
        If IsDate(v) Then
            t = Format(v, "dd/mm/yyyy")
        ElseIf IsNumeric(v) Then
            t = Trim(Format(v, rng.NumberFormat))
        End If
        On Error GoTo 0
    End If
    Rpt_Texte = Replace(t, Chr(10), Chr(11))             ' saut de ligne Excel -> saut de ligne PowerPoint
End Function

' Colonnes du détail affichées dans le rapport, dans l'ordre d'apparition.
' Règle : la ligne LIGNE_CHOIX_COLONNES (28) de la feuille Report contient un 1 (affichée) ou un 0 (masquée)
' au-dessus de chaque colonne, de B à AN. La colonne du nom du produit est toujours affichée en première
' position (l'ISIN est écrit sous le nom, donc B et C ne sont jamais ajoutées en plus).
' Si personne n'a encore rempli cette ligne, on prend la sélection par défaut (Rpt_ColonnesParDefaut).
Private Function Rpt_ColonnesAffichees(ws As Worksheet) As Collection
    Dim colonnes As Collection
    Dim c As Long
    Dim ligneRemplie As Boolean
    Dim defaut As Variant
    Dim v As Variant

    Set colonnes = New Collection
    colonnes.Add colNomProduit

    For c = COLONNE_DEBUT_CHOIX To COLONNE_FIN_CHOIX
        v = ws.Cells(LIGNE_CHOIX_COLONNES, c).Value
        If Not IsError(v) Then
            If Not IsEmpty(v) Then
                If IsNumeric(v) Then ligneRemplie = True
            End If
        End If
    Next c

    If Not ligneRemplie Then
        For Each defaut In Rpt_ColonnesParDefaut()
            colonnes.Add CLng(defaut)
        Next defaut
    Else
        For c = COLONNE_DEBUT_CHOIX To COLONNE_FIN_CHOIX
            If c <> colIsin And c <> colNomC And c <> colNomProduit Then
                If Rpt_ColonneChoisie(ws, c) Then colonnes.Add c
            End If
        Next c
    End If

    Set Rpt_ColonnesAffichees = colonnes
End Function

' Vrai si la cellule de choix (ligne 28) de la colonne vaut 1
Private Function Rpt_ColonneChoisie(ws As Worksheet, c As Long) As Boolean
    Dim v As Variant

    v = ws.Cells(LIGNE_CHOIX_COLONNES, c).Value
    If IsError(v) Then Exit Function
    If IsEmpty(v) Then Exit Function
    If IsNumeric(v) Then Rpt_ColonneChoisie = (CDbl(v) = 1)
End Function

' Sélection utilisée tant que la ligne 28 n'est pas remplie (= le tableau de la maquette), repérée par les titres :
' date d'achat, PAM, encours initial, coupons reçus, VL, perf sous-jacent, sous-jacent, coupon formule,
' rappel potentiel, gains, seuils, description et émetteur. Les colonnes sont rangées dans l'ordre de la feuille.
' La colonne VL s'appelle "VL Vente indic" ou "VL Achat, courtage inclus..." selon la cellule S26 : on accepte les deux.
Private Function Rpt_ColonnesParDefaut() As Collection
    Dim titres As Variant, titre As Variant
    Dim liste As Collection
    Dim retenue(1 To NB_COLONNES_LUES) As Boolean
    Dim c As Long

    titres = Array("DATE D", "PAM", "ENCOURS INITIAL", "COUPONS RE", "VL VENTE", "VL ACHAT", "PERF. SJ", "SOUS", _
                   "COUPON FORMULE", "RAPPEL POTENTIEL", "GAIN ACT", "GAIN SI RAPPEL", "GAIN ANNUALIS", _
                   "SEUIL RAPPEL", "SEUIL COUPON", "SEUIL CAPITAL", "(CG)", "EMETTEUR")
    For Each titre In titres
        c = Rpt_TrouverTitre(CStr(titre))
        If c > 0 Then retenue(c) = True
    Next titre

    Set liste = New Collection
    For c = 1 To NB_COLONNES_LUES
        If retenue(c) And c <> colNomProduit Then liste.Add c
    Next c
    Set Rpt_ColonnesParDefaut = liste
End Function

' Titre d'une colonne dans le tableau du détail
Private Function Rpt_TitreColonne(ws As Worksheet, c As Long, dateClose As Date) As String
    Select Case c
        Case colNomProduit                                ' le titre de cette colonne est la date du rapport
            Rpt_TitreColonne = "Produit au " & Format(dateClose, "dd/mm/yyyy")
        Case Else
            Rpt_TitreColonne = Rpt_LibelleAffiche(Rpt_Nettoyer(Rpt_Texte(ws.Cells(LIGNE_ENTETE_RPT, c))))
    End Select
End Function

' Libellé écrit dans l'en-tête du tableau (comme sur la maquette) pour les titres Excel trop courts
Private Function Rpt_LibelleAffiche(titre As String) As String
    Select Case UCase(titre)
        Case "PAM": Rpt_LibelleAffiche = "Prix d'achat moyen"
        Case "GAIN ACT": Rpt_LibelleAffiche = "Gain actuel"
        Case "VL VENTE INDIC": Rpt_LibelleAffiche = "VL Vente indicative"
        Case Else: Rpt_LibelleAffiche = titre
    End Select
End Function

' Une ligne par produit : un texte par colonne affichée, puis l'ISIN en dernier élément.
' entetes reçoit les titres des colonnes, dans le même ordre.
Private Function Rpt_LireProduits(ws As Worksheet, dateClose As Date, ByRef entetes As Variant) As Collection
    Dim colonnes As Collection
    Dim res As Collection
    Dim ligne() As String
    Dim titres() As Variant
    Dim r As Long, derniere As Long, i As Long, nbCols As Long, colDescription As Long
    Dim isin As String

    Set colonnes = Rpt_ColonnesAffichees(ws)
    nbCols = colonnes.Count

    ReDim titres(0 To nbCols - 1)
    For i = 0 To nbCols - 1
        titres(i) = Rpt_TitreColonne(ws, CLng(colonnes(i + 1)), dateClose)
    Next i
    entetes = titres

    ' Colonne de description : son titre commence par "(CG)" ; un produit est Capital Garanti si sa description commence par "(CG)"
    Set produitsCG = CreateObject("Scripting.Dictionary")
    colDescription = 0
    For i = 1 To NB_COLONNES_LUES
        If colDescription = 0 And Left(titresEntete(i), 4) = "(CG)" Then colDescription = i
    Next i

    Set res = New Collection
    derniere = ws.Cells(ws.Rows.Count, colIsin).End(xlUp).Row
    For r = PREMIERE_LIGNE_RPT To derniere
        isin = Trim(Rpt_Texte(ws.Cells(r, colIsin)))
        If UCase(isin) = "CASH" Then Exit For             ' la ligne CASH termine la liste
        If isin <> "" And Not ws.Rows(r).Hidden Then
            ReDim ligne(0 To nbCols)
            For i = 0 To nbCols - 1
                ligne(i) = Rpt_Texte(ws.Cells(r, CLng(colonnes(i + 1))))
            Next i
            ligne(nbCols) = isin
            If colDescription > 0 Then
                If Left(UCase(Trim(Rpt_Texte(ws.Cells(r, colDescription)))), 4) = "(CG)" Then produitsCG(UCase(isin)) = True
            End If
            res.Add ligne
        End If
    Next r

    Set Rpt_LireProduits = res
End Function


' Lignes de la feuille Remboursements (créée par l'import) : titre en ligne 1, TOTAL en ligne 2,
' en-têtes en ligne 3, produits à partir de la ligne 4. Nothing s'il n'y en a pas.
' Les 12 colonnes du modèle sont toujours reprises ("-" quand le cours d'achat est inconnu).
' Le dernier élément de chaque ligne est l'ISIN ; la ligne de total est placée en première position.
Private Function Rpt_LireRembourses(wsReport As Worksheet, ByRef entetes As Variant) As Collection
    Dim wsR As Worksheet
    Dim nomFeuille As String, prefixe As String
    Dim colonnes As Variant
    Dim res As Collection
    Dim ligne As Variant
    Dim r As Long, j As Long, derniere As Long, nbCols As Long
    Dim titres() As Variant
    ' Une feuille de remboursements par feuille Report : préfixe (Config_Import) + nom du Report, ex. "Remb_Report2"
    prefixe = Rpt_LireParam("PREFIXE_FEUILLE_REMBOURSEMENTS")
    If prefixe = "" Then prefixe = "Remb_"
    nomFeuille = Left(prefixe & wsReport.Name, 31)

    On Error Resume Next
    Set wsR = ThisWorkbook.Worksheets(nomFeuille)
    On Error GoTo 0
    If wsR Is Nothing Then Exit Function
    If UCase(Rpt_Texte(wsR.Range("A3"))) <> "PRODUIT" Then Exit Function

    ' Dernière ligne de données (la première cellule vide en colonne A arrête la lecture)
    derniere = 3
    For r = 4 To wsR.Cells(wsR.Rows.Count, "A").End(xlUp).Row
        If Rpt_Texte(wsR.Cells(r, 1)) = "" Then Exit For
        derniere = r
    Next r
    If derniere < 4 Then Exit Function

    ' Toujours les 12 colonnes du modèle ; une information inconnue (cours d'achat, gain...) s'écrit "-"
    colonnes = Array(1, 3, 4, 5, 7, 8, 9, 10, 11, 12, 13, 14)
    nbCols = UBound(colonnes) + 1

    ReDim titres(0 To nbCols - 1)
    For j = 0 To nbCols - 1
        titres(j) = Rpt_Texte(wsR.Cells(3, colonnes(j)))
        If colonnes(j) = 7 Then titres(j) = "Coupons reçus"
    Next j
    entetes = titres

    Set res = New Collection
    For r = 4 To derniere
        ReDim ligne(0 To nbCols)
        For j = 0 To nbCols - 1
            ligne(j) = Rpt_TexteRemb(wsR, r, CLng(colonnes(j)))
        Next j
        ligne(nbCols) = Rpt_Texte(wsR.Cells(r, 2))
        res.Add ligne
    Next r

    ' Ligne de total (ligne 2 de la feuille), affichée en premier
    ReDim ligne(0 To nbCols)
    For j = 0 To nbCols - 1
        Select Case colonnes(j)
            Case 1: ligne(j) = "TOTAL REMBOURSÉ"
            Case 7, 10, 11, 12, 13, 14
                ligne(j) = Rpt_Texte(wsR.Cells(2, colonnes(j)))
                If ligne(j) = "" Then ligne(j) = "-"
            Case Else: ligne(j) = ""
        End Select
    Next j
    ligne(nbCols) = ""
    If res.Count > 0 Then res.Add ligne, , 1 Else res.Add ligne

    Set Rpt_LireRembourses = res
End Function

' Texte d'une cellule Remboursements, avec "-" quand l'information est inconnue
Private Function Rpt_TexteRemb(wsR As Worksheet, r As Long, c As Long) As String
    Dim v As Variant
    Dim t As String

    t = Rpt_Texte(wsR.Cells(r, c))
    v = wsR.Cells(r, c).Value

    Select Case c
        Case 4, 12, 13, 14                                ' date d'achat, gain, performance, perf annualisée
            If t = "" Then t = "-"
        Case 5, 7                                         ' cours d'achat, coupons : 0 = inconnu
            If t = "" Then
                t = "-"
            ElseIf Not IsError(v) Then
                If IsNumeric(v) Then
                    If CDbl(v) = 0 Then t = "-"
                End If
            End If
    End Select
    Rpt_TexteRemb = t
End Function

'======================================================================
' 4) POWERPOINT : DATES ET SYNTHESE (1/2)
'======================================================================

' Remplace toutes les dates du modèle par la date du rapport (celle de "Produit au"), sans toucher au reste des phrases :
' vraies dates (02.12.2026, 02/12/2026), dates-types ("XX.XX.20XX", "xx/xx/20xx") et mois ("Décembre 2026", "MOIS 20xx").
' Seules les zones de texte sont concernées (les tableaux ne sont pas touchés).
Private Sub Rpt_MettreAJourDates(pres As Object, dateJour As Date)
    Dim mois As Variant
    Dim reDate As Object
    Dim sld As Object, shp As Object
    Dim trouves As Object, trouve As Object
    Dim moisAnnee As String, texteTrouve As String, nouveau As String

    mois = Array("Janvier", "Février", "Mars", "Avril", "Mai", "Juin", "Juillet", "Août", "Septembre", "Octobre", "Novembre", "Décembre")
    moisAnnee = mois(Month(dateJour) - 1) & " " & Year(dateJour)

    Set reDate = CreateObject("VBScript.RegExp")
    reDate.Global = True
    reDate.IgnoreCase = True
    reDate.Pattern = "(\d{2}|XX)[./](\d{1,2}|XX?)[./](\d{4}|20XX)" & _
                     "|\b(janvier|février|mars|avril|mai|juin|juillet|août|septembre|octobre|novembre|décembre)\s+\d{4}" & _
                     "|MOIS\s+20XX"

    For Each sld In pres.Slides
        For Each shp In sld.Shapes
            If shp.HasTextFrame Then
                Set trouves = reDate.Execute(shp.TextFrame.TextRange.Text)
                For Each trouve In trouves
                    texteTrouve = trouve.Value
                    If InStr(texteTrouve, ".") > 0 Then
                        nouveau = Format(dateJour, "dd.mm.yyyy")
                    ElseIf InStr(texteTrouve, "/") > 0 Then
                        nouveau = Format(dateJour, "dd/mm/yyyy")
                    Else
                        nouveau = moisAnnee
                        If texteTrouve = UCase(texteTrouve) Then nouveau = UCase(moisAnnee)
                    End If
                    Rpt_RemplacerTexte shp.TextFrame.TextRange, texteTrouve, nouveau
                Next trouve
            End If
        Next shp
    Next sld
End Sub

Private Sub Rpt_RemplacerTexte(tr As Object, ancien As String, nouveau As String)
    Dim trouve As Object
    Dim n As Long

    If ancien = nouveau Then Exit Sub
    Do
        Set trouve = tr.Replace(ancien, nouveau)
        n = n + 1
    Loop While Not trouve Is Nothing And n < 20
End Sub

' Diapo "Synthèse (1/2)" : les formes du modèle (cartes, tableaux, barres, notes) sont REMPLIES, jamais redessinées.
' Elles sont retrouvées par leur nom (CarteChiffre1..6, TableauSynthese, TableauBarrieres, PosLabel1.., NotesSynthese) :
' on peut donc déplacer ou restyler ces formes dans PowerPoint, la macro garde la mise en forme du modèle.
' Les cellules d'Excel sont repérées par leurs libellés ("Portefeuille géré", "Portefeuille en vie", "Barrières",
' "Position des Autocalls"...), donc elles peuvent bouger dans la feuille sans casser la macro.
Private Sub Rpt_RemplirSynthese(sld As Object, ws As Worksheet)
    Dim ancre As Range, c As Range
    Dim topRow As Long, leftCol As Long, rightCol As Long, i As Long

    Set ancre = Rpt_Trouver(ws, "PORTEFEUILLE G", 1, 40, 10, 40)
    If ancre Is Nothing Then
        ' Plan B : le libellé est introuvable, on colle la zone d'Excel en image à la place des formes du modèle
        For i = sld.Shapes.Count To 1 Step -1
            If sld.Shapes(i).Type <> 14 Then
                If sld.Shapes(i).Top >= 126 And sld.Shapes(i).Top < 460 Then sld.Shapes(i).Delete
            End If
        Next i
        Rpt_SyntheseImage sld, ws
        Exit Sub
    End If

    topRow = ancre.Row
    leftCol = ancre.Column
    rightCol = leftCol + 8
    Set c = Rpt_Trouver(ws, "DURATION", topRow, topRow + 14, leftCol, leftCol + 14)
    If Not c Is Nothing Then rightCol = c.Column

    Rpt_SyntheseCartes sld, ws, topRow, leftCol, rightCol
    Rpt_SyntheseTableau sld, ws, topRow, leftCol, rightCol
    Rpt_SyntheseBarrieres sld, ws, topRow, leftCol, rightCol
    Rpt_SynthesePosition sld, ws, topRow, leftCol, rightCol
    Rpt_SyntheseNotes sld, ws, topRow, leftCol
End Sub

' Forme du modèle retrouvée par son nom (Nothing si elle n'existe pas)
Private Function Rpt_FormeNom(sld As Object, nom As String) As Object
    Dim shp As Object

    For Each shp In sld.Shapes
        If shp.Name = nom Then
            Set Rpt_FormeNom = shp
            Exit Function
        End If
    Next shp
End Function

' Forme qui se trouve à l'intérieur d'un groupe du modèle, retrouvée par son nom
Private Function Rpt_FormeDansGroupe(sld As Object, nom As String) As Object
    Dim shp As Object
    Dim i As Long

    For Each shp In sld.Shapes
        If shp.Type = 6 Then                              ' 6 = groupe
            For i = 1 To shp.GroupItems.Count
                If shp.GroupItems(i).Name = nom Then
                    Set Rpt_FormeDansGroupe = shp.GroupItems(i)
                    Exit Function
                End If
            Next i
        End If
    Next shp
End Function

' Remplace le texte du paragraphe numéro k en gardant sa mise en forme (police, taille, couleur, gras, italique)
Private Sub Rpt_EcrireParagraphe(tr As Object, k As Long, ByVal txt As String)
    Dim par As Object
    Dim n As Long

    If tr.Paragraphs.Count < k Then Exit Sub
    Set par = tr.Paragraphs(k)
    n = Len(par.Text)
    If Right(par.Text, 1) = vbCr Then n = n - 1
    If n > 0 Then
        par.Characters(1, n).Text = txt
    Else
        par.InsertBefore txt
    End If
End Sub

' Cartes de chiffres clés : le titre du modèle est conservé, seule la valeur (2e ligne) est remplacée.
' Les cartes sont lues de gauche à droite dans Excel (titre en haut, valeur dessous) et dans le modèle (CarteChiffre1..6).
' "Evolution" disparaît quand la VL du portefeuille est vide ; les cartes restantes sont alors réparties sur la même largeur.
Private Sub Rpt_SyntheseCartes(sld As Object, ws As Worksheet, topRow As Long, leftCol As Long, rightCol As Long)
    Dim formes() As Object
    Dim libelles(1 To 6) As String, valeurs(1 To 6) As String
    Dim retirer() As Boolean
    Dim nbExcel As Long, nbCartes As Long, nbGardees As Long
    Dim c As Long, i As Long, j As Long, k As Long
    Dim lbl As String, valeur As String
    Dim vlVide As Boolean
    Dim tmp As Object
    Dim xDebut As Single, xFin As Single, largeurTotale As Single, ecart As Single, x As Single

    nbExcel = 0
    For c = leftCol + 1 To rightCol
        lbl = Rpt_Nettoyer(Rpt_Texte(ws.Cells(topRow, c)))
        valeur = Rpt_Nettoyer(Rpt_Texte(ws.Cells(topRow + 1, c)))
        If lbl <> "" And nbExcel < 6 Then
            nbExcel = nbExcel + 1
            libelles(nbExcel) = lbl
            valeurs(nbExcel) = valeur
        End If
    Next c

    ' Cartes du modèle (en haut de la diapo), triées de gauche à droite
    ReDim formes(1 To 12)
    For i = 1 To sld.Shapes.Count
        If Left(sld.Shapes(i).Name, 12) = "CarteChiffre" And sld.Shapes(i).Top < 180 And nbCartes < 12 Then
            nbCartes = nbCartes + 1
            Set formes(nbCartes) = sld.Shapes(i)
        End If
    Next i
    If nbCartes = 0 Then Exit Sub
    For i = 1 To nbCartes - 1
        For j = i + 1 To nbCartes
            If formes(j).Left < formes(i).Left Then
                Set tmp = formes(i)
                Set formes(i) = formes(j)
                Set formes(j) = tmp
            End If
        Next j
    Next i

    vlVide = Rpt_VLPortefeuilleVide(ws)
    ReDim retirer(1 To nbCartes)
    For i = 1 To nbCartes
        ' Chaque carte reçoit la valeur d'Excel qui porte le même titre ; titre inconnu : ordre d'Excel
        k = Rpt_IndexLibelle(formes(i).TextFrame.TextRange.Paragraphs(1).Text, libelles, nbExcel)
        If k = 0 Then k = i
        If k > nbExcel Then
            retirer(i) = True                             ' pas de valeur dans Excel pour cette carte
        ElseIf Left(UCase(libelles(k)), 9) = "EVOLUTION" And vlVide Then
            retirer(i) = True                             ' pas de VL : l'évolution n'a pas de sens
        Else
            If valeurs(k) = "" Then valeurs(k) = "-"
            Rpt_EcrireParagraphe formes(i).TextFrame.TextRange, 2, valeurs(k)
            If i >= 4 Then
                ' cartes grises (encours remboursé, performance, contribution) : le chiffre prend la couleur du titre de la carte
                formes(i).TextFrame.TextRange.Paragraphs(2).Font.Color.RGB = formes(i).TextFrame.TextRange.Paragraphs(1).Font.Color.RGB
            End If
            If Left(UCase(libelles(k)), 9) = "EVOLUTION" Then
                If Left(valeurs(k), 1) = "-" Then
                    formes(i).TextFrame.TextRange.Paragraphs(2).Font.Color.RGB = Rpt_Rouge()
                Else
                    formes(i).TextFrame.TextRange.Paragraphs(2).Font.Color.RGB = Rpt_VertFonce()
                End If
            End If
        End If
    Next i

    ' Cartes retirées : on les supprime et on répartit les autres sur la largeur d'origine
    xDebut = formes(1).Left
    xFin = formes(nbCartes).Left + formes(nbCartes).Width
    For i = 1 To nbCartes
        If retirer(i) Then
            formes(i).Delete
        Else
            nbGardees = nbGardees + 1
            largeurTotale = largeurTotale + formes(i).Width
        End If
    Next i
    If nbGardees < nbCartes And nbGardees > 1 Then
        ecart = (xFin - xDebut - largeurTotale) / (nbGardees - 1)
        x = xDebut
        For i = 1 To nbCartes
            If Not retirer(i) Then
                formes(i).Left = x
                x = x + formes(i).Width + ecart
            End If
        Next i
    End If
End Sub

' Numéro (1..nb) du libellé d'Excel qui correspond au titre d'une carte du modèle (10 premiers caractères, sans tenir
' compte des majuscules) ; 0 si aucun ne correspond.
Private Function Rpt_IndexLibelle(ByVal titreCarte As String, libelles() As String, nb As Long) As Long
    Dim i As Long
    Dim cible As String

    cible = Left(UCase(Rpt_Nettoyer(Replace(Replace(titreCarte, vbCr, " "), Chr(11), " "))), 10)
    If cible = "" Then Exit Function
    For i = 1 To nb
        If Left(UCase(Rpt_Nettoyer(libelles(i))), 10) = cible Then
            Rpt_IndexLibelle = i
            Exit Function
        End If
    Next i
End Function

' Vrai si la VL du portefeuille (ligne "PORTEFEUILLE", colonne "VL Actuelle") est vide ou à 0
Private Function Rpt_VLPortefeuilleVide(ws As Worksheet) As Boolean
    Dim entete As Range
    Dim colVL As Long, r As Long
    Dim v As Variant

    Set entete = Rpt_Trouver(ws, "POCHE", 12, 40, 4, 9)
    If entete Is Nothing Then Exit Function
    colVL = 0
    For r = entete.Column To entete.Column + 12
        If Left(UCase(Rpt_Nettoyer(Rpt_Texte(ws.Cells(entete.Row, r)))), 11) = "VL ACTUELLE" Then
            colVL = r
            Exit For
        End If
    Next r
    If colVL = 0 Then Exit Function

    For r = entete.Row + 1 To entete.Row + 12
        If UCase(Trim(Rpt_Nettoyer(Rpt_Texte(ws.Cells(r, entete.Column))))) = "PORTEFEUILLE" Then
            v = ws.Cells(r, colVL).Value
            If IsError(v) Or IsEmpty(v) Then
                Rpt_VLPortefeuilleVide = True
            ElseIf IsNumeric(v) Then
                Rpt_VLPortefeuilleVide = (CDbl(v) = 0)
            End If
            Exit Function
        End If
    Next r
End Function

' Tableau "Portefeuille en vie" : de sa ligne de titres jusqu'à "Poche Cash".
' Dans le modèle : ligne 1 = ligne vide, ligne 2 = en-têtes (conservés), lignes suivantes = données.
' Les lignes en trop sont supprimées, les lignes manquantes ajoutées (copie de la dernière ligne).
Private Sub Rpt_SyntheseTableau(sld As Object, ws As Worksheet, topRow As Long, leftCol As Long, rightCol As Long)
    Dim hdr As Range, poche As Range
    Dim shp As Object, tbl As Object
    Dim hr As Long, lastR As Long, nbCols As Long, nbDonnees As Long, i As Long, j As Long, colCoupon As Long
    Dim txt As String, premier As String
    Dim estTotal As Boolean
    Dim couleurNormale As Long, couleur As Long

    Set shp = Rpt_FormeNom(sld, "TableauSynthese")
    If shp Is Nothing Then Exit Sub
    Set hdr = Rpt_Trouver(ws, "PORTEFEUILLE EN VIE", topRow, topRow + 14, leftCol, leftCol)
    If hdr Is Nothing Then Exit Sub
    hr = hdr.Row
    Set poche = Rpt_Trouver(ws, "POCHE CASH", hr + 1, hr + 14, leftCol, leftCol)
    If poche Is Nothing Then lastR = hr + 6 Else lastR = poche.Row

    Set tbl = shp.Table
    nbCols = rightCol - leftCol + 1
    If nbCols > tbl.Columns.Count Then nbCols = tbl.Columns.Count
    nbDonnees = lastR - hr

    Do While tbl.Rows.Count - 2 > nbDonnees And tbl.Rows.Count > 3
        tbl.Rows(tbl.Rows.Count).Delete
    Loop
    Do While tbl.Rows.Count - 2 < nbDonnees
        tbl.Rows.Add
    Loop

    colCoupon = 0                                         ' colonne "Coupon Formule" repérée par le titre de l'en-tête du modèle
    For j = 2 To nbCols
        If Left(UCase(Rpt_Nettoyer(tbl.Cell(2, j).Shape.TextFrame.TextRange.Text)), 14) = "COUPON FORMULE" Then colCoupon = j
    Next j

    For i = 1 To nbDonnees
        premier = UCase(Rpt_Nettoyer(Rpt_Texte(ws.Cells(hr + i, leftCol))))
        estTotal = (Left(premier, 5) = "TOTAL")
        If estTotal Then couleurNormale = RGB(0, 60, 60) Else couleurNormale = RGB(0, 0, 0)
        For j = 1 To nbCols
            txt = Rpt_Nettoyer(Rpt_Texte(ws.Cells(hr + i, leftCol + j - 1)))
            If j = 1 Then
                Rpt_EcrireLibelle tbl.Cell(i + 2, 1), txt
            Else
                couleur = couleurNormale
                If Left(txt, 1) = "-" And Rpt_EstNombre(txt) Then couleur = Rpt_Rouge()
                If COUPONS_EN_BLEU And j = colCoupon Then couleur = Rpt_Bleu()   ' colonne "Coupon Formule" : même bleu que le détail
                Rpt_EcrireChiffre tbl.Cell(i + 2, j), txt, couleur
            End If
        Next j
    Next i
End Sub

' Libellé de ligne : si la cellule du modèle a deux lignes ("Actions" puis "(Non Garanti)" en italique),
' le texte est coupé au premier "(".
Private Sub Rpt_EcrireLibelle(cel As Object, txt As String)
    Dim tr As Object
    Dim p As Long
    Dim ligne1 As String, ligne2 As String

    Set tr = cel.Shape.TextFrame.TextRange
    If tr.Paragraphs.Count >= 2 Then
        p = InStr(txt, "(")
        If p > 1 Then
            ligne1 = Trim(Left(txt, p - 1))
            ligne2 = Mid(txt, p)
        Else
            ligne1 = txt
            ligne2 = ""
        End If
        Rpt_EcrireParagraphe tr, 1, ligne1
        Rpt_EcrireParagraphe tr, 2, ligne2
    Else
        Rpt_EcrireParagraphe tr, 1, txt
    End If
End Sub

' Chiffre d'une cellule du tableau de synthèse : Lato 9 gras, centré, dans la couleur demandée
Private Sub Rpt_EcrireChiffre(cel As Object, txt As String, couleur As Long)
    With cel.Shape.TextFrame.TextRange
        .Text = txt
        .Font.Name = "Lato"
        .Font.Size = 9
        .Font.Bold = True
        .Font.Color.RGB = couleur
        .ParagraphFormat.Alignment = 2
    End With
End Sub

' Barrières : le tableau du modèle est rempli (seuil capital / coupon / rappel en pire, moyenne et meilleur),
' et le titre "Périmètre Equity Autocall (N Produits)" est mis à jour.
Private Sub Rpt_SyntheseBarrieres(sld As Object, ws As Worksheet, topRow As Long, leftCol As Long, rightCol As Long)
    Dim rb As Range, c As Range
    Dim noms As Variant
    Dim cols(0 To 2) As Long
    Dim lignes As Collection
    Dim br As Long, k As Long, m As Long, r As Long, i As Long, j As Long, tmp As Long
    Dim titre As String, txt As String
    Dim shp As Object, tbl As Object, forme As Object

    Set rb = Rpt_Trouver(ws, "BARRI", topRow, topRow + 40, leftCol, leftCol)
    If rb Is Nothing Then Exit Sub
    br = rb.Row

    ' Titres des 3 colonnes : "Pire / Moyenne / Meilleur" (ou "Worst / Moy / Best" dans les anciennes versions)
    noms = Array(Array("PIRE", "WORST"), Array("MOY"), Array("MEILLEUR", "BEST"))
    For k = 0 To 2
        Set c = Nothing
        For m = 0 To UBound(noms(k))
            If c Is Nothing Then Set c = Rpt_Trouver(ws, CStr(noms(k)(m)), br, br + 2, leftCol + 1, rightCol)
        Next m
        If c Is Nothing Then Exit Sub
        cols(k) = c.Column
    Next k
    For i = 0 To 1                                        ' colonnes dans l'ordre où elles apparaissent dans la feuille
        For j = i + 1 To 2
            If cols(j) < cols(i) Then
                tmp = cols(i): cols(i) = cols(j): cols(j) = tmp
            End If
        Next j
    Next i

    Set lignes = New Collection
    For r = br + 1 To br + 10
        If Left(UCase(Rpt_Nettoyer(Rpt_Texte(ws.Cells(r, leftCol)))), 5) = "SEUIL" Then lignes.Add r
    Next r

    ' Titre : "Périmètre Equity Autocall (N Produits)" (forme du modèle placée en haut du bloc de droite)
    titre = ""
    Set c = Rpt_TrouverContient(ws, "EQUITY", br, br + 1, leftCol + 1, rightCol)
    If Not c Is Nothing Then titre = Rpt_Nettoyer(Rpt_Texte(c))
    If titre <> "" Then
        titre = Replace(titre, "Pdts", "Produits")
        titre = Replace(titre, "(1 Produits", "(1 Produit")
        For Each forme In sld.Shapes
            If Left(forme.Name, 12) = "CarteChiffre" And forme.Top >= 180 Then forme.TextFrame.TextRange.Text = titre
        Next forme
    End If

    Set shp = Rpt_FormeNom(sld, "TableauBarrieres")
    If shp Is Nothing Or lignes.Count = 0 Then Exit Sub
    Set tbl = shp.Table
    Do While tbl.Rows.Count - 1 > lignes.Count And tbl.Rows.Count > 2
        tbl.Rows(tbl.Rows.Count).Delete
    Loop
    Do While tbl.Rows.Count - 1 < lignes.Count
        tbl.Rows.Add
    Loop

    For i = 1 To lignes.Count
        r = lignes(i)
        tbl.Cell(i + 1, 1).Shape.TextFrame.TextRange.Text = Rpt_Nettoyer(Rpt_Texte(ws.Cells(r, leftCol)))
        For j = 0 To 2
            txt = Rpt_Nettoyer(Rpt_Texte(ws.Cells(r, cols(j))))
            tbl.Cell(i + 1, j + 2).Shape.TextFrame.TextRange.Text = txt
            ' Couleurs comme dans Excel : vert quand la valeur est négative, rouge quand elle est positive
            If Rpt_EstNombre(txt) Then
                If Rpt_Valeur(txt) < 0 Then
                    tbl.Cell(i + 1, j + 2).Shape.TextFrame.TextRange.Font.Color.RGB = Rpt_VertTexte()
                ElseIf Rpt_Valeur(txt) > 0 Then
                    tbl.Cell(i + 1, j + 2).Shape.TextFrame.TextRange.Font.Color.RGB = Rpt_Rouge()
                End If
            End If
        Next j
    Next i
End Sub

' Position des autocalls : pour chaque ligne du modèle (PosLabel, PosFond, PosBarre, PosValeur), le texte
' "N produits (x %)" est mis à jour et la barre prend la largeur du pourcentage. Les lignes absentes d'Excel sont masquées.
Private Sub Rpt_SynthesePosition(sld As Object, ws As Worksheet, topRow As Long, leftCol As Long, rightCol As Long)
    Dim pc As Range
    Dim lignes As Collection
    Dim r As Long, i As Long, p As Long, q As Long, deuxPoints As Long
    Dim t As String, reste As String
    Dim pct As Double
    Dim it As Variant
    Dim fond As Object, barre As Object, valeur As Object, groupe As Object, etiquette As Object
    Dim visible As Long

    Set pc = Rpt_Trouver(ws, "POSITION DES AUTOCALLS", topRow, topRow + 30, leftCol, rightCol)
    If pc Is Nothing Then Exit Sub

    Set lignes = New Collection
    For r = pc.Row + 1 To pc.Row + 6
        t = Rpt_Nettoyer(Rpt_Texte(ws.Cells(r, pc.Column)))
        If t <> "" Then
            deuxPoints = InStrRev(t, ":")
            If deuxPoints > 0 Then reste = Trim(Mid(t, deuxPoints + 1)) Else reste = ""
            pct = 0
            p = InStr(reste, "(")
            q = InStr(reste, "%")
            If p > 0 And q > p Then pct = Val(Replace(Mid(reste, p + 1, q - p - 1), ",", "."))
            lignes.Add Array(Rpt_AjouterProduits(reste), pct)
        End If
    Next r

    For i = 1 To 4
        Set fond = Rpt_FormeDansGroupe(sld, "PosFond" & i)
        Set barre = Rpt_FormeDansGroupe(sld, "PosBarre" & i)
        Set valeur = Rpt_FormeDansGroupe(sld, "PosValeur" & i)
        Set etiquette = Rpt_FormeDansGroupe(sld, "PosLabel" & i)
        If i <= lignes.Count Then
            visible = -1
            it = lignes(i)
            If Not valeur Is Nothing Then valeur.TextFrame.TextRange.Text = CStr(it(0))
            If Not fond Is Nothing Then
                If barre Is Nothing And (it(1) > 0 Or (i = 4 And Val(CStr(it(0))) > 0)) Then
                    ' pas de barre dans le modèle pour cette ligne (ex. "en-dessous du seuil capital") : on en ajoute une en rouge
                    Set barre = sld.Shapes.AddShape(1, fond.Left, fond.Top, fond.Width * Rpt_LargeurPct(CDbl(it(1))) / 100, fond.Height)
                    barre.Name = "PosBarre" & i
                    barre.Fill.ForeColor.RGB = Rpt_Rouge()
                    barre.Line.Visible = 0
                ElseIf Not barre Is Nothing Then
                    If it(1) > 0 Or (i = 4 And Val(CStr(it(0))) > 0) Then
                        barre.Visible = -1
                        barre.Width = fond.Width * Rpt_LargeurPct(CDbl(it(1))) / 100
                    Else
                        barre.Visible = 0
                    End If
                End If
                ' "En-dessous du seuil capital" (4e ligne) : barre rouge dès qu'il y a au moins un produit
                If i = 4 And Val(CStr(it(0))) > 0 Then
                    If Not barre Is Nothing Then
                        barre.Fill.Visible = -1
                        barre.Fill.Solid
                        barre.Fill.ForeColor.RGB = Rpt_Rouge()
                    End If
                End If
            End If
        Else
            visible = 0
        End If
        If visible = 0 Then                               ' ligne absente d'Excel : on la masque
            If Not valeur Is Nothing Then valeur.Visible = 0
            If Not fond Is Nothing Then fond.Visible = 0
            If Not barre Is Nothing Then barre.Visible = 0
            If Not etiquette Is Nothing Then etiquette.Visible = 0
        End If
    Next i
End Sub

' Largeur de barre en % ; une barre à 0 % mais avec des produits reste visible (3 %)
Private Function Rpt_LargeurPct(pct As Double) As Double
    If pct <= 0 Then Rpt_LargeurPct = 3 Else Rpt_LargeurPct = pct
End Function

' "3 (100%)" -> "3 produits (100%)" ; "0" -> "0 produit" (le mot est ajouté s'il manque)
Private Function Rpt_AjouterProduits(ByVal texte As String) As String
    Dim n As Long, i As Long
    Dim chiffres As String, reste As String

    Rpt_AjouterProduits = texte
    If InStr(LCase(texte), "produit") > 0 Then Exit Function
    For i = 1 To Len(texte)
        If Mid(texte, i, 1) Like "[0-9]" Then chiffres = chiffres & Mid(texte, i, 1) Else Exit For
    Next i
    If chiffres = "" Then Exit Function
    n = CLng(chiffres)
    reste = Mid(texte, Len(chiffres) + 1)
    If n > 1 Then
        Rpt_AjouterProduits = chiffres & " produits" & reste
    Else
        Rpt_AjouterProduits = chiffres & " produit" & reste
    End If
End Function

' Notes de bas de tableau : les lignes d'Excel qui commencent par "(" sous le bloc des barrières.
' Chaque note remplace le paragraphe du modèle qui commence par la même référence : "(*)", "(1)", "(2)", "(3)".
Private Sub Rpt_SyntheseNotes(sld As Object, ws As Worksheet, topRow As Long, leftCol As Long)
    Dim rb As Range
    Dim forme As Object
    Dim r As Long, cc As Long, k As Long, fin As Long
    Dim t As String, reference As String
    Dim tr As Object

    Set rb = Rpt_Trouver(ws, "BARRI", topRow, topRow + 40, leftCol, leftCol)
    If rb Is Nothing Then Exit Sub
    Set forme = Rpt_FormeNom(sld, "NotesSynthese")
    If forme Is Nothing Then Exit Sub
    Set tr = forme.TextFrame.TextRange

    For r = rb.Row + 1 To rb.Row + 14
        For cc = leftCol To leftCol + 3
            t = Rpt_Nettoyer(Rpt_Texte(ws.Cells(r, cc)))
            If Left(t, 1) = "(" Then
                fin = InStr(t, ")")
                If fin > 1 Then
                    reference = Left(t, fin)
                    For k = 1 To tr.Paragraphs.Count
                        If Left(Trim(tr.Paragraphs(k).Text), Len(reference)) = reference Then
                            Rpt_EcrireParagraphe tr, k, t
                            Exit For
                        End If
                    Next k
                End If
                Exit For
            End If
        Next cc
    Next r
End Sub

' Plan B si le libellé "Portefeuille géré" est introuvable : la zone U8:AC28 collée en image
Private Sub Rpt_SyntheseImage(sld As Object, ws As Worksheet)
    Dim shp As Object
    Dim echelle As Single

    ws.Activate
    Set shp = Rpt_CollerImage(sld, ws.Range("U8:AC28"))
    shp.Name = "SyntheseExcel"
    shp.LockAspectRatio = -1
    echelle = 864.6 / shp.Width
    If 236 / shp.Height < echelle Then echelle = 236 / shp.Height
    shp.Width = shp.Width * echelle
    shp.Left = 46.2 + (864.6 - shp.Width) / 2
    shp.Top = 168
End Sub

' Copie une plage Excel et la colle dans la diapo en image vectorielle (sinon bitmap). Retourne la forme collée.
Private Function Rpt_CollerImage(sld As Object, zone As Range) As Object
    Dim rng As Object
    Dim essai As Long

    On Error Resume Next
    For essai = 1 To 3
        Err.Clear
        zone.CopyPicture 1, -4147                         ' tel qu'affiché à l'écran, image vectorielle
        DoEvents
        Set rng = sld.Shapes.PasteSpecial(2)              ' 2 = métafichier amélioré (net à toute taille)
        If Err.Number = 0 Then
            Set Rpt_CollerImage = rng.Item(1)
            Exit Function
        End If
        Application.Wait Now + TimeSerial(0, 0, 1)
    Next essai

    Err.Clear                                             ' plan B : image bitmap
    zone.CopyPicture 1, 2
    DoEvents
    Set rng = sld.Shapes.PasteSpecial(1)
    If Err.Number = 0 Then
        Set Rpt_CollerImage = rng.Item(1)
        Exit Function
    End If
    On Error GoTo 0

    Err.Raise 513, , "Impossible de coller la zone de synthèse (" & zone.Address(False, False) & ")"
End Function

'======================================================================
' 5) POWERPOINT : GRAPHIQUES (diapo Synthèse 2/2)
'======================================================================

' Les graphiques de la feuille Report sont repris tels quels (même type, mêmes couleurs, mêmes libellés).
' Chaque image d'exemple du modèle (diapo "Synthèse 2/2") sert d'EMPLACEMENT : le graphique d'Excel est collé à
' la même position et à la même taille, puis l'image d'exemple est supprimée. Les emplacements sont pris dans
' l'ordre de lecture (haut vers bas, puis gauche vers droite), comme les graphiques de la feuille.
' Si le modèle n'a plus aucune image d'exemple, les graphiques sont rangés en grille centrée (voir RATIO_BLOC_GRAPHIQUE).
Private Sub Rpt_RemplirGraphiques(sld As Object, ws As Worksheet)
    Dim graphiques As Collection
    Dim shp As Object
    Dim nbGraphiques As Long, nbEmplacements As Long, i As Long, j As Long, k As Long
    Dim cle(1 To 12) As Double
    Dim noms(1 To 12) As String
    Dim gauche(1 To 12) As Single, haut(1 To 12) As Single, largeur(1 To 12) As Single, hauteur(1 To 12) As Single
    Dim tmpD As Double, tmpS As Single, tmpN As String
    Dim nbColonnes As Long, nbLignes As Long, ligne As Long, positionDansLigne As Long, nbDansCetteLigne As Long, numero As Long
    Dim largeurBloc As Single, hauteurBloc As Single, largeurLigne As Single
    Dim x As Single, y As Single

    Set graphiques = Rpt_ListerGraphiques(ws)
    nbGraphiques = graphiques.Count
    If nbGraphiques = 0 Then Exit Sub

    ' Emplacements = images d'exemple du modèle dans la zone des graphiques
    For Each shp In sld.Shapes
        If shp.Type = 13 And shp.Top >= 126 And shp.Top < 460 And nbEmplacements < 12 Then
            nbEmplacements = nbEmplacements + 1
            noms(nbEmplacements) = shp.Name
            gauche(nbEmplacements) = shp.Left
            haut(nbEmplacements) = shp.Top
            largeur(nbEmplacements) = shp.Width
            hauteur(nbEmplacements) = shp.Height
            cle(nbEmplacements) = Int(shp.Top / 30) * 10000 + shp.Left        ' une rangée = images à moins de 30 pt d'écart
        End If
    Next shp

    If nbEmplacements > 0 Then
        For i = 1 To nbEmplacements - 1                   ' tri : haut vers bas, puis gauche vers droite
            For j = i + 1 To nbEmplacements
                If cle(j) < cle(i) Then
                    tmpD = cle(i): cle(i) = cle(j): cle(j) = tmpD
                    tmpN = noms(i): noms(i) = noms(j): noms(j) = tmpN
                    tmpS = gauche(i): gauche(i) = gauche(j): gauche(j) = tmpS
                    tmpS = haut(i): haut(i) = haut(j): haut(j) = tmpS
                    tmpS = largeur(i): largeur(i) = largeur(j): largeur(j) = tmpS
                    tmpS = hauteur(i): hauteur(i) = hauteur(j): hauteur(j) = tmpS
                End If
            Next j
        Next i

        For k = 1 To nbGraphiques
            If k <= nbEmplacements Then
                Rpt_PlacerGraphique sld, graphiques(k), gauche(k), haut(k), largeur(k), hauteur(k)
                sld.Shapes(sld.Shapes.Count).Name = "Graphique" & k
            End If
        Next k
        For i = 1 To nbEmplacements                       ' les images d'exemple disparaissent
            Set shp = Rpt_FormeNom(sld, noms(i))
            If Not shp Is Nothing Then shp.Delete
        Next i
        Exit Sub
    End If

    ' Plan B : pas d'image d'exemple dans le modèle -> grille centrée
    If nbGraphiques = 1 Then
        nbColonnes = 1
    ElseIf nbGraphiques <= 4 Then
        nbColonnes = 2
    Else
        nbColonnes = 3
    End If
    nbLignes = (nbGraphiques + nbColonnes - 1) \ nbColonnes

    hauteurBloc = (H_GRAPH - (nbLignes - 1) * ECART_GRAPHIQUES) / nbLignes
    largeurBloc = hauteurBloc * RATIO_BLOC_GRAPHIQUE
    If nbColonnes * largeurBloc + (nbColonnes - 1) * ECART_GRAPHIQUES > LARGEUR_UTILE Then
        largeurBloc = (LARGEUR_UTILE - (nbColonnes - 1) * ECART_GRAPHIQUES) / nbColonnes
    End If

    numero = 0
    For ligne = 1 To nbLignes
        nbDansCetteLigne = nbColonnes
        If nbGraphiques - numero < nbColonnes Then nbDansCetteLigne = nbGraphiques - numero
        largeurLigne = nbDansCetteLigne * largeurBloc + (nbDansCetteLigne - 1) * ECART_GRAPHIQUES
        x = X_GAUCHE + (LARGEUR_UTILE - largeurLigne) / 2
        y = Y_GRAPH + (ligne - 1) * (hauteurBloc + ECART_GRAPHIQUES)

        For positionDansLigne = 1 To nbDansCetteLigne
            numero = numero + 1
            Rpt_PlacerGraphique sld, graphiques(numero), x, y, largeurBloc, hauteurBloc
            x = x + largeurBloc + ECART_GRAPHIQUES
        Next positionDansLigne
    Next ligne
End Sub

' Graphiques de la feuille, triés dans l'ordre de lecture (haut vers bas, gauche vers droite). 6 au maximum.
Private Function Rpt_ListerGraphiques(ws As Worksheet) As Collection
    Dim liste As Collection
    Dim co As ChartObject
    Dim tous() As ChartObject
    Dim n As Long, i As Long, j As Long
    Dim tmp As ChartObject
    Dim apres As Boolean

    Set liste = New Collection
    n = ws.ChartObjects.Count
    If n = 0 Then
        Set Rpt_ListerGraphiques = liste
        Exit Function
    End If

    ReDim tous(1 To n)
    i = 0
    For Each co In ws.ChartObjects
        i = i + 1
        Set tous(i) = co
    Next co

    For i = 1 To n - 1                                    ' tri : une rangée = graphiques à moins de 30 pt de différence
        For j = i + 1 To n
            If Abs(tous(j).Top - tous(i).Top) < 30 Then
                apres = (tous(j).Left < tous(i).Left)
            Else
                apres = (tous(j).Top < tous(i).Top)
            End If
            If apres Then
                Set tmp = tous(i)
                Set tous(i) = tous(j)
                Set tous(j) = tmp
            End If
        Next j
    Next i

    For i = 1 To n
        If liste.Count < MAX_GRAPHIQUES Then liste.Add tous(i)
    Next i
    Set Rpt_ListerGraphiques = liste
End Function

' Copie un graphique Excel dans la diapo, à la taille demandée.
' Le graphique est d'abord redimensionné dans Excel au même format que l'emplacement (avec la même densité
' de texte), copié en image vectorielle (nette à toute taille), puis remis à sa taille d'origine.
Private Sub Rpt_PlacerGraphique(sld As Object, co As ChartObject, x As Single, y As Single, w As Single, h As Single)
    Dim largeurOrigine As Single, hauteurOrigine As Single, agrandissement As Double
    Dim shp As Object, rng As Object
    Dim essai As Long
    Dim fichier As String

    largeurOrigine = co.Width
    hauteurOrigine = co.Height
    agrandissement = Sqr(w * h / (largeurOrigine * hauteurOrigine))

    On Error Resume Next
    co.Width = w / agrandissement
    co.Height = h / agrandissement

    For essai = 1 To 3
        Err.Clear
        co.Copy
        DoEvents
        Set rng = sld.Shapes.PasteSpecial(2)              ' 2 = image métafichier (nette à toute taille)
        If Err.Number = 0 Then
            Set shp = rng.Item(1)
            Exit For
        End If
        Application.Wait Now + TimeSerial(0, 0, 1)
    Next essai

    If shp Is Nothing Then                                ' plan B : export PNG
        Err.Clear
        fichier = Environ("TEMP") & "\rpt_graphique_" & Format(Now, "hhnnss") & "_" & Int(Rnd * 10000) & ".png"
        co.Chart.Export fichier, "PNG"
        Set shp = sld.Shapes.AddPicture(fichier, 0, -1, x, y)
        Kill fichier
    End If

    co.Width = largeurOrigine                             ' le graphique d'Excel retrouve sa taille
    co.Height = hauteurOrigine
    On Error GoTo 0

    If shp Is Nothing Then Err.Raise 513, , "Impossible de copier le graphique """ & co.Name & """ dans la diapo."

    On Error Resume Next
    shp.Fill.Visible = -1                                 ' fond blanc (certains graphiques d'Excel sont transparents)
    shp.Fill.Solid
    shp.Fill.ForeColor.RGB = RGB(255, 255, 255)
    shp.Fill.Transparency = 0
    On Error GoTo 0

    shp.LockAspectRatio = 0
    shp.Left = x
    shp.Top = y
    shp.Width = w
    shp.Height = h
End Sub

'======================================================================
' 6) POWERPOINT : TABLEAUX PAGINES (DETAIL PRODUITS ET REMBOURSES)
'======================================================================

' Sous-titre de la diapo ("Au jj.mm.aaaa") : "(i/N)" est ajouté quand il y a plusieurs pages
Private Sub Rpt_SousTitre(sld As Object, dateJour As Date, numero As Long, total As Long)
    Dim shp As Object
    Dim t As String

    t = "Au " & Format(dateJour, "dd.mm.yyyy")
    If total > 1 Then t = t & " (" & numero & "/" & total & ")"
    For Each shp In sld.Shapes
        If shp.HasTextFrame Then
            If shp.Top < 140 Then
                If Left(shp.TextFrame.TextRange.Text, 3) = "Au " Then
                    shp.TextFrame.TextRange.Text = t
                    Exit Sub
                End If
            End If
        End If
    Next shp
End Sub

' Clé d'une colonne du détail, déduite de son titre : permet de reconnaître la même colonne dans le modèle
' ("Prix d'achat moyen") et dans Excel ("PAM"), et de gérer "VL Vente indic" ou "VL Achat, courtage inclus...".
' Un titre inconnu sert lui-même de clé.
Private Function Rpt_CleColonne(ByVal titre As String) As String
    Dim t As String

    t = UCase(Rpt_Nettoyer(titre))
    Select Case True
        Case Left(t, 6) = "DATE D": Rpt_CleColonne = "DATE_ACHAT"
        Case t = "PAM" Or Left(t, 6) = "PRIX D": Rpt_CleColonne = "PAM"
        Case Left(t, 15) = "ENCOURS INITIAL": Rpt_CleColonne = "ENCOURS_INITIAL"
        Case Left(t, 10) = "COUPONS RE": Rpt_CleColonne = "COUPONS_RECUS"
        Case Left(t, 2) = "VL": Rpt_CleColonne = "VL"
        Case Left(t, 8) = "PERF. SJ": Rpt_CleColonne = "PERF_SJ"
        Case Left(t, 4) = "SOUS": Rpt_CleColonne = "SOUS_JACENT"
        Case Left(t, 14) = "COUPON FORMULE": Rpt_CleColonne = "COUPON_FORMULE"
        Case Left(t, 16) = "RAPPEL POTENTIEL": Rpt_CleColonne = "RAPPEL_POTENTIEL"
        Case Left(t, 8) = "GAIN ACT": Rpt_CleColonne = "GAIN_ACTUEL"
        Case Left(t, 14) = "GAIN SI RAPPEL": Rpt_CleColonne = "GAIN_SI_RAPPEL"
        Case Left(t, 13) = "GAIN ANNUALIS": Rpt_CleColonne = "GAIN_ANNUALISE"
        Case Left(t, 12) = "SEUIL RAPPEL": Rpt_CleColonne = "SEUIL_RAPPEL"
        Case Left(t, 12) = "SEUIL COUPON": Rpt_CleColonne = "SEUIL_COUPON"
        Case Left(t, 13) = "SEUIL CAPITAL": Rpt_CleColonne = "SEUIL_CAPITAL"
        Case Left(t, 4) = "(CG)": Rpt_CleColonne = "DESCRIPTION"
        Case Left(t, 8) = "EMETTEUR": Rpt_CleColonne = "EMETTEUR"
        Case Else: Rpt_CleColonne = t
    End Select
End Function

' Tableau principal d'une diapo du modèle ("TableauRapport"), sinon le premier tableau visible de la bonne taille
Private Function Rpt_TableauRapport(sld As Object, mode As String) As Object
    Dim shp As Object

    Set shp = Rpt_FormeNom(sld, "TableauRapport")
    If Not shp Is Nothing Then
        If shp.HasTable Then
            Set Rpt_TableauRapport = shp
            Exit Function
        End If
    End If
    If mode = "DETAIL" Then
        Set Rpt_TableauRapport = Rpt_TableauNb(sld, COLS_DETAIL_MIN, COLS_DETAIL_MAX)
    Else
        Set Rpt_TableauRapport = Rpt_TableauNb(sld, COLS_REMB_MIN, COLS_REMB_MAX)
    End If
End Function

' Prépare le tableau du modèle avant de remplir les pages. Retourne, pour chaque colonne du tableau, le numéro de
' la colonne correspondante dans "entetes" (0 = aucune).
'   DETAIL : une colonne du modèle absente de la sélection (ligne 28) est supprimée ; une colonne choisie qui n'existe
'            pas dans le modèle est ajoutée ; les colonnes gardent la largeur totale d'origine ;
'            l'en-tête de la 1re colonne devient "Produit au jj/mm/aaaa" (date d'Excel).
'   REMB   : le modèle a 12 colonnes ; sans cours d'achat connu (7 colonnes dans Excel) on garde les 7 colonnes utiles.
Private Function Rpt_AdapterColonnes(shp As Object, entetes As Variant, mode As String) As Long()
    Dim tbl As Object
    Dim mapCol() As Long
    Dim utilise() As Boolean
    Dim cleSel() As String
    Dim gardees As Variant
    Dim nbSel As Long, nbTbl As Long, i As Long, j As Long, k As Long, pos As Long
    Dim cle As String
    Dim largeurAvant As Single, largeurApres As Single, somme As Single
    Dim garder As Boolean

    Set tbl = shp.Table
    nbSel = UBound(entetes) + 1
    nbTbl = tbl.Columns.Count

    For j = 1 To nbTbl
        largeurAvant = largeurAvant + tbl.Columns(j).Width
    Next j
    For i = 2 To tbl.Rows.Count
        somme = somme + tbl.Rows(i).Height
    Next i
    If tbl.Rows.Count > 1 Then hauteurLigneModele = somme / (tbl.Rows.Count - 1)

    ReDim mapCol(1 To nbTbl + nbSel + 2)
    ReDim utilise(1 To nbSel + 1)
    ReDim cleSel(1 To nbSel)

    If mode = "REMB" Then
        If nbSel = 7 And nbTbl = 12 Then
            gardees = Array(1, 2, 5, 6, 7, 8, 9)         ' Produit, Nominal, Coupons reçus, Date remb., Cours remb., Montant brut, Total reçu
            For j = nbTbl To 1 Step -1
                garder = False
                For k = 0 To UBound(gardees)
                    If gardees(k) = j Then garder = True
                Next k
                If Not garder Then tbl.Columns(j).Delete
            Next j
            nbTbl = tbl.Columns.Count
        End If
        For j = 1 To nbTbl
            If j <= nbSel Then mapCol(j) = j
        Next j
    Else
        For i = 1 To nbSel
            cleSel(i) = Rpt_CleColonne(CStr(entetes(i - 1)))
        Next i
        mapCol(1) = 1
        utilise(1) = True
        For j = 2 To nbTbl
            cle = Rpt_CleColonne(tbl.Cell(1, j).Shape.TextFrame.TextRange.Text)
            For i = 2 To nbSel
                If Not utilise(i) Then
                    If cleSel(i) = cle Then
                        mapCol(j) = i
                        utilise(i) = True
                        Exit For
                    End If
                End If
            Next i
        Next j

        For j = nbTbl To 2 Step -1                        ' colonnes du modèle non choisies : supprimées
            If mapCol(j) = 0 Then
                tbl.Columns(j).Delete
                For k = j To nbTbl - 1
                    mapCol(k) = mapCol(k + 1)
                Next k
                mapCol(nbTbl) = 0
                nbTbl = nbTbl - 1
            End If
        Next j

        For i = 2 To nbSel                                ' colonnes choisies absentes du modèle : ajoutées
            If Not utilise(i) Then
                pos = 2
                For j = 2 To nbTbl
                    If mapCol(j) < i Then pos = j + 1
                Next j
                If pos > nbTbl Then tbl.Columns.Add Else tbl.Columns.Add pos
                For k = nbTbl To pos Step -1
                    mapCol(k + 1) = mapCol(k)
                Next k
                mapCol(pos) = i
                nbTbl = nbTbl + 1
                Rpt_FormaterColonneAjoutee tbl, pos, CStr(entetes(i - 1))
            End If
        Next i

        tbl.Cell(1, 1).Shape.TextFrame.TextRange.Text = CStr(entetes(0))
    End If

    If tbl.Columns.Count <> nbTbl Then nbTbl = tbl.Columns.Count
    largeurApres = 0
    For j = 1 To nbTbl
        largeurApres = largeurApres + tbl.Columns(j).Width
    Next j
    If largeurApres > 0 And Abs(largeurApres - largeurAvant) > 0.5 Then
        For j = 1 To nbTbl
            tbl.Columns(j).Width = tbl.Columns(j).Width * largeurAvant / largeurApres
        Next j
    End If

    If mode <> "REMB" Then Rpt_PlacerSeparateurs tbl

    Rpt_AdapterColonnes = mapCol
End Function

' Traits verticaux du détail : seulement 2, placés par le titre des colonnes (donc justes même si les colonnes changent) :
'   - avant "VL Vente / VL Achat" (ou avant "Perf. Sj." si la VL n'est pas affichée)
'   - avant "Sous-Jacent"
' Tous les autres traits verticaux (ceux du modèle, ceux copiés avec les colonnes ajoutées, celui avant "Gain actuel") sont effacés.
' Le style du trait (couleur, épaisseur) est repris du modèle, en-tête et corps séparément.
Private Sub Rpt_PlacerSeparateurs(tbl As Object)
    Dim couleurEnt As Long, couleurCorps As Long
    Dim epaisseurEnt As Single, epaisseurCorps As Single
    Dim j As Long, i As Long, cote As Long, nbCol As Long
    Dim cle As String
    Dim colVL As Long, colPerf As Long, colSJ As Long
    Dim avant(1 To 2) As Long, k As Long

    nbCol = tbl.Columns.Count
    couleurEnt = RGB(166, 166, 166): epaisseurEnt = 1
    couleurCorps = RGB(166, 166, 166): epaisseurCorps = 1

    On Error Resume Next
    For j = 1 To nbCol                                    ' style relevé sur le premier trait vertical visible du modèle
        For cote = 2 To 4 Step 2
            If tbl.Cell(1, j).Borders(cote).Visible And tbl.Cell(1, j).Borders(cote).Weight > 0 Then
                couleurEnt = tbl.Cell(1, j).Borders(cote).ForeColor.RGB
                epaisseurEnt = tbl.Cell(1, j).Borders(cote).Weight
            End If
            If tbl.Rows.Count > 1 Then
                If tbl.Cell(2, j).Borders(cote).Visible And tbl.Cell(2, j).Borders(cote).Weight > 0 Then
                    couleurCorps = tbl.Cell(2, j).Borders(cote).ForeColor.RGB
                    epaisseurCorps = tbl.Cell(2, j).Borders(cote).Weight
                End If
            End If
        Next cote
    Next j
    Err.Clear
    On Error GoTo 0

    For j = 1 To nbCol                                    ' 1) on efface tous les traits verticaux
        For i = 1 To tbl.Rows.Count
            Rpt_EffacerBordure tbl.Cell(i, j), 2
            Rpt_EffacerBordure tbl.Cell(i, j), 4
        Next i
        cle = Rpt_CleColonne(tbl.Cell(1, j).Shape.TextFrame.TextRange.Text)
        If cle = "VL" Then colVL = j
        If cle = "PERF_SJ" Then colPerf = j
        If cle = "SOUS_JACENT" Then colSJ = j
    Next j

    If colVL > 0 Then avant(1) = colVL Else avant(1) = colPerf
    avant(2) = colSJ

    For k = 1 To 2                                        ' 2) on retrace les deux traits
        If avant(k) > 1 Then
            For i = 1 To tbl.Rows.Count
                If i = 1 Then
                    Rpt_TracerBordure tbl.Cell(i, avant(k)), 2, couleurEnt, epaisseurEnt
                    Rpt_TracerBordure tbl.Cell(i, avant(k) - 1), 4, couleurEnt, epaisseurEnt
                Else
                    Rpt_TracerBordure tbl.Cell(i, avant(k)), 2, couleurCorps, epaisseurCorps
                    Rpt_TracerBordure tbl.Cell(i, avant(k) - 1), 4, couleurCorps, epaisseurCorps
                End If
            Next i
        End If
    Next k
End Sub

Private Sub Rpt_TracerBordure(cel As Object, cote As Long, couleur As Long, epaisseur As Single)
    On Error Resume Next
    With cel.Borders(cote)
        .Visible = -1
        .Transparency = 0
        .ForeColor.RGB = couleur
        .Weight = epaisseur
    End With
    Err.Clear
    On Error GoTo 0
End Sub

Private Sub Rpt_EffacerBordure(cel As Object, cote As Long)
    On Error Resume Next
    cel.Borders(cote).Visible = 0
    cel.Borders(cote).Transparency = 1
    Err.Clear
    On Error GoTo 0
End Sub

' Copie la mise en forme d'une cellule de tableau vers une autre (PowerPoint n'en copie pas quand il ajoute une
' ligne ou une colonne) : fond, marges, alignement vertical, bordures, et police / taille / gras / couleur de chaque paragraphe.
' La cellule d'arrivée reçoit aussi le texte d'exemple de la cellule d'origine, qui sera remplacé ensuite sans perdre la forme.
Private Sub Rpt_CopierFormatCellule(src As Object, dst As Object)
    Dim k As Long, p As Long, nbPar As Long

    On Error Resume Next
    dst.Shape.TextFrame.TextRange.Text = src.Shape.TextFrame.TextRange.Text
    dst.Shape.TextFrame.MarginLeft = src.Shape.TextFrame.MarginLeft
    dst.Shape.TextFrame.MarginRight = src.Shape.TextFrame.MarginRight
    dst.Shape.TextFrame.MarginTop = src.Shape.TextFrame.MarginTop
    dst.Shape.TextFrame.MarginBottom = src.Shape.TextFrame.MarginBottom
    dst.Shape.TextFrame.VerticalAnchor = src.Shape.TextFrame.VerticalAnchor
    dst.Shape.Fill.Solid
    dst.Shape.Fill.ForeColor.RGB = src.Shape.Fill.ForeColor.RGB

    nbPar = src.Shape.TextFrame.TextRange.Paragraphs.Count
    For p = 1 To nbPar
        With dst.Shape.TextFrame.TextRange.Paragraphs(p)
            .Font.Name = src.Shape.TextFrame.TextRange.Paragraphs(p).Font.Name
            .Font.Size = src.Shape.TextFrame.TextRange.Paragraphs(p).Font.Size
            .Font.Bold = src.Shape.TextFrame.TextRange.Paragraphs(p).Font.Bold
            .Font.Italic = src.Shape.TextFrame.TextRange.Paragraphs(p).Font.Italic
            .Font.Color.RGB = src.Shape.TextFrame.TextRange.Paragraphs(p).Font.Color.RGB
            .ParagraphFormat.Alignment = src.Shape.TextFrame.TextRange.Paragraphs(p).ParagraphFormat.Alignment
        End With
    Next p

    For k = 1 To 4                                        ' 1 haut, 2 gauche, 3 bas, 4 droite
        If src.Borders(k).Visible Then
            dst.Borders(k).Visible = -1
            dst.Borders(k).ForeColor.RGB = src.Borders(k).ForeColor.RGB
            dst.Borders(k).Weight = src.Borders(k).Weight
        Else
            dst.Borders(k).Visible = 0
        End If
    Next k
    Err.Clear
    On Error GoTo 0
End Sub

' Colonne ajoutée dans le tableau du détail : elle copie la mise en forme de la colonne de gauche, avec le fond de
' la ligne (comme la 1re colonne) et l'en-tête du titre choisi.
Private Sub Rpt_FormaterColonneAjoutee(tbl As Object, pos As Long, titre As String)
    Dim i As Long

    tbl.Columns(pos).Width = 58                           ' assez large pour des titres comme "Pondération"
    For i = 1 To tbl.Rows.Count
        Rpt_CopierFormatCellule tbl.Cell(i, pos - 1), tbl.Cell(i, pos)
        On Error Resume Next
        If i > 1 Then tbl.Cell(i, pos).Shape.Fill.ForeColor.RGB = tbl.Cell(i, 1).Shape.Fill.ForeColor.RGB
        If i > 1 Then tbl.Cell(i, pos).Shape.TextFrame.TextRange.Font.Color.RGB = RGB(0, 0, 0)   ' pas la couleur d'exemple de la colonne voisine
        tbl.Cell(i, pos).Shape.TextFrame.TextRange.ParagraphFormat.Alignment = 2
        On Error GoTo 0
    Next i
    tbl.Cell(1, pos).Shape.TextFrame.TextRange.Text = titre
End Sub

' Remplit les diapos page après page, à partir du tableau du modèle.
' 1) le tableau est adapté aux colonnes choisies ; 2) une copie intacte de la diapo sert à créer les pages suivantes ;
' 3) chaque page garde la mise en forme du modèle ; si le tableau descend trop bas malgré tout (textes très longs),
' la dernière ligne passe à la page suivante. Retourne la liste des diapos utilisées.
Private Function Rpt_Paginer(sldDepart As Object, entetes As Variant, lignes As Collection, _
                             maxParPage As Long, mode As String, dateTitre As Date) As Collection

    Dim pages As Collection
    Dim sld As Object, sldModele As Object, shp As Object
    Dim colVersSel() As Long
    Dim idx As Long, nb As Long, k As Long, i As Long

    Set shp = Rpt_TableauRapport(sldDepart, mode)
    If shp Is Nothing Then Err.Raise 513, , "Tableau du modèle introuvable (diapo " & sldDepart.SlideIndex & ")."

    For i = sldDepart.Shapes.Count To 1 Step -1           ' tableau de référence hors diapo (ou autre tableau) : retiré
        If sldDepart.Shapes(i).HasTable Then
            If sldDepart.Shapes(i).Name <> shp.Name Then sldDepart.Shapes(i).Delete
        End If
    Next i
    Set shp = Rpt_TableauRapport(sldDepart, mode)

    colVersSel = Rpt_AdapterColonnes(shp, entetes, mode)
    Set sldModele = sldDepart.Duplicate.Item(1)           ' copie intacte (colonnes adaptées, lignes d'exemple)

    Set pages = New Collection
    idx = 1
    Do While idx <= lignes.Count
        If pages.Count = 0 Then
            Set sld = sldDepart
        Else
            Set sld = sldModele.Duplicate.Item(1)
            sld.MoveTo pages(pages.Count).SlideIndex + 1
        End If
        pages.Add sld

        nb = Rpt_RemplirPage(sld, entetes, lignes, idx, maxParPage, mode, colVersSel)
        idx = idx + nb
    Loop
    sldModele.Delete

    For k = 1 To pages.Count
        Rpt_SousTitre pages(k), dateTitre, k, pages.Count
    Next k

    Set Rpt_Paginer = pages
End Function

' Remplit le tableau d'une page. Retourne le nombre de lignes de données réellement placées.
Private Function Rpt_RemplirPage(sld As Object, entetes As Variant, lignes As Collection, idx As Long, _
                                 maxParPage As Long, mode As String, colVersSel() As Long) As Long

    Dim shp As Object, tbl As Object
    Dim ligne As Variant
    Dim nbSel As Long, nbMax As Long, nbPlaces As Long, i As Long, j As Long, s As Long
    Dim premiereEstTotal As Boolean
    Dim ligneModele As Long

    Set shp = Rpt_TableauRapport(sld, mode)
    Set tbl = shp.Table
    nbSel = UBound(entetes) + 1

    nbMax = lignes.Count - idx + 1
    If nbMax > maxParPage Then nbMax = maxParPage

    If mode = "DETAIL" Then
        If nbMax > tbl.Rows.Count - 1 Then nbMax = tbl.Rows.Count - 1     ' le modèle a 7 lignes de produits
        Do While tbl.Rows.Count - 1 > nbMax
            tbl.Rows(tbl.Rows.Count).Delete
        Loop
    Else
        ligne = lignes(idx)
        premiereEstTotal = (UCase(Left(CStr(ligne(0)), 5)) = "TOTAL")
        If Not premiereEstTotal Then tbl.Rows(2).Delete   ' la ligne de total du modèle ne sert que sur la 1re page
        ligneModele = tbl.Rows.Count                      ' ligne de produit du modèle (mise en forme à copier)
        Do While tbl.Rows.Count - 1 < nbMax
            tbl.Rows.Add                                  ' PowerPoint ajoute une ligne vide : on lui copie la mise en forme du modèle
            For j = 1 To tbl.Columns.Count
                Rpt_CopierFormatCellule tbl.Cell(ligneModele, j), tbl.Cell(tbl.Rows.Count, j)
            Next j
        Loop
        Do While tbl.Rows.Count - 1 > nbMax
            tbl.Rows(tbl.Rows.Count).Delete
        Loop
    End If

    For i = 1 To nbMax
        ligne = lignes(idx + i - 1)
        For j = 1 To tbl.Columns.Count
            s = colVersSel(j)
            If s > 0 Then Rpt_EcrireCelluleCorps tbl.Cell(i + 1, j), CStr(ligne(s - 1)), CStr(ligne(nbSel)), j, CStr(entetes(s - 1)), mode
        Next j
        On Error Resume Next
        tbl.Rows(i + 1).Height = hauteurLigneModele
        On Error GoTo 0
    Next i

    ' Contrôle de débordement : on retire des lignes tant que le tableau descend trop bas
    nbPlaces = nbMax
    Do While nbPlaces > 1 And Rpt_BasTableau(shp) > LIMITE_BAS
        tbl.Rows(nbPlaces + 1).Delete
        nbPlaces = nbPlaces - 1
    Loop

    Rpt_RemplirPage = nbPlaces
End Function

' Écrit une cellule de données en gardant la mise en forme du modèle (police, taille, fond, bordures).
' Seules les couleurs de chiffres sont recalculées : VL, perf du sous-jacent et seuils (détail) ; gains et perfs (remboursés).
Private Sub Rpt_EcrireCelluleCorps(cel As Object, ByVal txt As String, ByVal isin As String, ByVal j As Long, _
                                   ByVal titre As String, ByVal mode As String)
    Dim tr As Object
    Dim t As String, cleColonne As String
    Dim couleur As Long

    Set tr = cel.Shape.TextFrame.TextRange

    If j = 1 Then                                         ' produit : nom en gras, ISIN en petit gris dessous
        Rpt_EcrireParagraphe tr, 1, Rpt_Nettoyer(txt)
        If tr.Paragraphs.Count >= 2 Then Rpt_EcrireParagraphe tr, 2, isin
        ' Produit Capital Garanti : nom en vert (l'ISIN et les autres produits gardent la couleur du modèle)
        If CG_EN_VERT And mode = "DETAIL" And Not produitsCG Is Nothing Then
            If produitsCG.Exists(UCase(Trim(isin))) Then tr.Paragraphs(1).Font.Color.RGB = Rpt_VertTexte()
        End If
        Exit Sub
    End If

    tr.Text = txt
    t = UCase(Trim(titre))
    If mode = "DETAIL" Then
        cleColonne = Rpt_CleColonne(titre)
        If COUPONS_EN_BLEU And (cleColonne = "COUPON_FORMULE" Or cleColonne = "COUPONS_RECUS") Then tr.Font.Color.RGB = Rpt_Bleu()
        If Left(t, 8) = "VL VENTE" Or Left(t, 8) = "VL ACHAT" Or Left(t, 8) = "PERF. SJ" Or Left(t, 5) = "SEUIL" Then
            couleur = Rpt_CouleurDetail(titre, txt)
            If couleur < 0 Then couleur = RGB(0, 0, 0)
            tr.Font.Color.RGB = couleur
        End If
    ElseIf Left(t, 4) = "GAIN" Or Left(t, 4) = "PERF" Then
        If Rpt_EstNombre(txt) Then
            If Rpt_Valeur(txt) < 0 Then tr.Font.Color.RGB = Rpt_Rouge() Else tr.Font.Color.RGB = Rpt_VertTexte()
        End If
    End If
End Sub

' Bas réel du tableau : haut + somme des hauteurs de lignes (plus fiable que la hauteur de la forme)
Private Function Rpt_BasTableau(shp As Object) As Single
    Dim i As Long
    Dim total As Single

    On Error Resume Next
    For i = 1 To shp.Table.Rows.Count
        total = total + shp.Table.Rows(i).Height
    Next i
    On Error GoTo 0
    If total < shp.Height Then total = shp.Height
    Rpt_BasTableau = shp.Top + total
End Function

' Couleurs du détail produits, comme dans le modèle. -1 = ne pas changer.
'   col 2 (VL) : rouge sous 100%, vert sinon ; col 3 (perf sous-jacent) : rouge si négatif, vert sinon
'   col 11, 12, 13 (seuils rappel / coupon / capital) : vert si négatif, noir sinon
Private Function Rpt_CouleurDetail(nomCol As String, txt As String) As Long
    Dim titre As String

    Rpt_CouleurDetail = -1
    If Not Rpt_EstNombre(txt) Then Exit Function
    titre = UCase(Trim(nomCol))

    If Left(titre, 8) = "VL VENTE" Or Left(titre, 8) = "VL ACHAT" Then   ' VL : rouge sous 100%, vert sinon
        If Rpt_Valeur(txt) < 100 Then Rpt_CouleurDetail = Rpt_Rouge() Else Rpt_CouleurDetail = Rpt_VertTexte()
    ElseIf Left(titre, 8) = "PERF. SJ" Then              ' performance du sous-jacent : rouge si négative
        If Rpt_Valeur(txt) < 0 Then Rpt_CouleurDetail = Rpt_Rouge() Else Rpt_CouleurDetail = Rpt_VertTexte()
    ElseIf Left(titre, 5) = "SEUIL" Then                 ' seuils : vert quand ils sont sous le niveau actuel
        If Rpt_Valeur(txt) < 0 Then Rpt_CouleurDetail = Rpt_VertTexte()
    End If
End Function

'======================================================================
' 7) OUTILS
'======================================================================

' Première cellule de la plage dont le texte commence par "debut" (majuscules, sans retours à la ligne)
Private Function Rpt_Trouver(ws As Worksheet, debut As String, r1 As Long, r2 As Long, c1 As Long, c2 As Long) As Range
    Dim r As Long, c As Long
    Dim d As String

    d = UCase(debut)
    For r = r1 To r2
        For c = c1 To c2
            If Left(UCase(Rpt_Nettoyer(Rpt_Texte(ws.Cells(r, c)))), Len(d)) = d Then
                Set Rpt_Trouver = ws.Cells(r, c)
                Exit Function
            End If
        Next c
    Next r
End Function

' Première cellule de la plage dont le texte contient "morceau"
Private Function Rpt_TrouverContient(ws As Worksheet, morceau As String, r1 As Long, r2 As Long, c1 As Long, c2 As Long) As Range
    Dim r As Long, c As Long
    Dim m As String

    m = UCase(morceau)
    For r = r1 To r2
        For c = c1 To c2
            If InStr(UCase(Rpt_Texte(ws.Cells(r, c))), m) > 0 Then
                Set Rpt_TrouverContient = ws.Cells(r, c)
                Exit Function
            End If
        Next c
    Next r
End Function

' Texte sur une seule ligne
Private Function Rpt_Nettoyer(ByVal t As String) As String
    t = Replace(t, Chr(11), " ")
    t = Replace(t, Chr(13), " ")
    t = Replace(t, Chr(10), " ")
    Do While InStr(t, "  ") > 0                          ' "Encours  Actuel" -> "Encours Actuel"
        t = Replace(t, "  ", " ")
    Loop
    Rpt_Nettoyer = Trim(t)
End Function

' "101,30%", "-13.03%", "1 234,5" -> vrai ; "NR", "-", "100%CG" -> faux
Private Function Rpt_EstNombre(txt As String) As Boolean
    Dim s As String
    Dim i As Long
    Dim aChiffre As Boolean

    s = Rpt_Propre(txt)
    If s = "" Then Exit Function
    For i = 1 To Len(s)
        Select Case Mid(s, i, 1)
            Case "0" To "9": aChiffre = True
            Case ".", "-", "+"
            Case Else: Exit Function
        End Select
    Next i
    Rpt_EstNombre = aChiffre
End Function

Private Function Rpt_Valeur(txt As String) As Double
    Rpt_Valeur = Val(Rpt_Propre(txt))                     ' Val lit toujours le point comme séparateur décimal
End Function

Private Function Rpt_Propre(txt As String) As String
    Dim s As String
    s = Replace(txt, "%", "")
    s = Replace(s, " ", "")
    s = Replace(s, Chr(160), "")
    s = Replace(s, ",", ".")
    Rpt_Propre = s
End Function

